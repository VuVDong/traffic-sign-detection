"""PA1 Small-Sign & Long-Tail Custom Losses for YOLO26 (NMS-free, DFL-free).

Implements:
1. Normalized Wasserstein Distance (NWD) + CIoU hybrid box loss (Wang et al., 2021)
   in pixel space so tiny traffic signs (<32x32 px) retain smooth non-zero gradients
   even at zero IoU overlap.
2. SlideLoss hard-boundary weighting (Yu et al., 2023) + smooth inverse-power
   Class-Balanced BCE weights computed from training labels only.
3. SmallSignTrainer factory wiring directly into Ultralytics' native E2ELoss
   (preserving ProgLoss one2many -> one2one decay and keeping best.pt 100% vanilla
   Ultralytics with zero custom pickled classes).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import BboxLoss, E2ELoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist, make_anchors


def bbox_nwd(
    pred_bboxes: torch.Tensor,
    target_bboxes: torch.Tensor,
    c: float = 12.8,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute Normalized 2D Gaussian Wasserstein Distance between xyxy boxes in pixel space.

    Args:
        pred_bboxes: Predicted xyxy boxes in pixels, shape (N, 4).
        target_bboxes: Target xyxy boxes in pixels, shape (N, 4).
        c: Dataset scale constant in pixels (default 12.8 for 640px small signs).
        eps: Numerical stability epsilon.

    Returns:
        Tensor of shape (N, 1) in (0, 1], where 1.0 means identical boxes.
    """
    px1, py1, px2, py2 = pred_bboxes.unbind(-1)
    gx1, gy1, gx2, gy2 = target_bboxes.unbind(-1)

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    gw = (gx2 - gx1).clamp(min=eps)
    gh = (gy2 - gy1).clamp(min=eps)

    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)
    gcx = 0.5 * (gx1 + gx2)
    gcy = 0.5 * (gy1 + gy2)

    w2_sq = (pcx - gcx).pow(2) + (pcy - gcy).pow(2) + 0.25 * ((pw - gw).pow(2) + (ph - gh).pow(2))
    return torch.exp(-torch.sqrt(w2_sq + eps) / c).unsqueeze(-1)


def compute_train_class_weights(
    data_yaml: Path | str,
    nc: int,
    gamma: float = 0.20,
    clip_min: float = 0.6,
    clip_max: float = 2.0,
) -> torch.Tensor:
    """Compute smooth inverse-power class weights from training labels only."""
    data_path = Path(data_yaml).resolve()
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or ".")
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    train_img_dir = root / cfg["train"]
    train_lbl_dir = train_img_dir.parent / "labels"

    counts = np.zeros(nc, dtype=np.float64)
    if not train_lbl_dir.is_dir():
        raise FileNotFoundError(f"Missing train labels: {train_lbl_dir}")
    for lbl_file in train_lbl_dir.glob("*.txt"):
        for line in lbl_file.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if not parts:
                continue
            cid = float(parts[0])
            if len(parts) != 5 or not cid.is_integer() or not 0 <= cid < nc:
                raise ValueError(f"Invalid label in {lbl_file}: {line}")
            counts[int(cid)] += 1

    pos = counts[counts > 0]
    if len(pos) == 0:
        raise ValueError(f"No labeled boxes in {train_lbl_dir}")

    median_cnt = float(np.median(pos))
    safe_counts = np.where(counts > 0, counts, median_cnt)
    weights = np.power(median_cnt / safe_counts, gamma)
    weights = np.clip(weights, clip_min, clip_max)
    weights = weights / float(weights.mean())
    return torch.tensor(weights, dtype=torch.float32)


class SmallSignBboxLoss(BboxLoss):
    """Hybrid CIoU + pixel-space NWD box loss preserving YOLO26's DFL-free normalized L1 branch.

    When `scale_aware=True` (PA1 v2 SA-NWD), NWD weight decays smoothly with target pixel area:
        w_nwd(A) = nwd_weight * exp(-A / scale_area_ref)
    so tiny signs (<32x32 px) receive smooth Wasserstein guidance while medium/large boxes
    stay ~100% pure CIoU.
    """

    def __init__(
        self,
        reg_max: int = 16,
        nwd_weight: float = 0.5,
        nwd_c: float = 12.8,
        scale_aware: bool = False,
        scale_area_ref: float = 1024.0,
    ):
        super().__init__(reg_max)
        self.nwd_weight = float(nwd_weight)
        self.nwd_c = float(nwd_c)
        self.scale_aware = bool(scale_aware)
        self.scale_area_ref = float(scale_area_ref)

    def _effective_nwd_weight(self, target_px: torch.Tensor) -> torch.Tensor | float:
        if not self.scale_aware:
            return self.nwd_weight
        gw = (target_px[:, 2] - target_px[:, 0]).clamp(min=1e-7)
        gh = (target_px[:, 3] - target_px[:, 1]).clamp(min=1e-7)
        area = (gw * gh).detach()
        return (self.nwd_weight * torch.exp(-area / self.scale_area_ref)).unsqueeze(-1)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fg_idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_idx].sum(-1, keepdim=True)

        pred_fg = pred_bboxes[fg_idx]
        target_fg = target_bboxes[fg_idx]
        ciou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)

        # Convert stride-unit boxes back to pixel scale so NWD constant C and area are physically calibrated
        stride_fg = stride[fg_idx[1]] if stride.ndim == 2 else stride[fg_idx]
        pred_px = pred_fg * stride_fg
        target_px = target_fg * stride_fg
        nwd = bbox_nwd(pred_px, target_px, c=self.nwd_c)
        w_nwd = self._effective_nwd_weight(target_px)

        box_err = (1.0 - w_nwd) * (1.0 - ciou) + w_nwd * (1.0 - nwd)
        loss_iou = (box_err * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_idx]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2].div_(imgsz[1])
            target_ltrb[..., 1::2].div_(imgsz[0])
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2].div_(imgsz[1])
            pred_dist[..., 1::2].div_(imgsz[0])
            loss_dfl = (
                F.l1_loss(pred_dist[fg_idx], target_ltrb[fg_idx], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class SmallSignDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with NWD+CIoU box loss, SlideLoss boundary weighting, and smooth class weights."""

    def __init__(
        self,
        model: torch.nn.Module,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        nwd_weight: float = 0.5,
        nwd_c: float = 12.8,
        use_slide: bool = True,
        scale_aware: bool = False,
        scale_area_ref: float = 1024.0,
    ):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bbox_loss = SmallSignBboxLoss(
            self.reg_max,
            nwd_weight=nwd_weight,
            nwd_c=nwd_c,
            scale_aware=scale_aware,
            scale_area_ref=scale_area_ref,
        ).to(self.device)
        self.use_slide = bool(use_slide)
        self._slide_mu = 0.5

    def _slide_weights(self, iou_fg: torch.Tensor) -> torch.Tensor:
        """Compute bounded SlideLoss weights in [1.0, e] emphasizing boundary hard positives."""
        # EMA validation shares this criterion and must not update the training threshold.
        if torch.is_grad_enabled():
            batch_mu = float(iou_fg.mean().item())
            self._slide_mu = float(np.clip(0.9 * self._slide_mu + 0.1 * batch_mu, 0.2, 0.85))
        mu = self._slide_mu
        w = torch.ones_like(iou_fg)
        mid = (iou_fg > mu - 0.1) & (iou_fg < mu)
        high = iou_fg >= mu
        w = torch.where(mid, torch.full_like(iou_fg, float(np.exp(1.0 - mu))), w)
        w = torch.where(high, torch.exp(1.0 - iou_fg), w)
        return w

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs
    ) -> tuple:
        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)
        target_bboxes_stride = target_bboxes / stride_tensor

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.use_slide and fg_mask.any():
            fg_idx = fg_mask.nonzero(as_tuple=True)
            with torch.no_grad():
                iou_fg = bbox_iou(
                    pred_bboxes[fg_idx].detach(),
                    target_bboxes_stride[fg_idx],
                    xywh=False,
                    CIoU=False,
                ).squeeze(-1).clamp(0.0, 1.0)
            sw = self._slide_weights(iou_fg).unsqueeze(-1).to(dtype)
            # Apply SlideLoss weight to foreground entries out-of-place for safe autograd
            slide_map = torch.ones((batch_size, pred_scores.shape[1], 1), device=self.device, dtype=dtype)
            slide_map[fg_idx] = sw
            bce_loss = bce_loss * slide_map

        if self.class_weights is not None:
            bce_loss = bce_loss * self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes_stride,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0].mul_(self.hyp.box)
        loss[1].mul_(self.hyp.cls)
        loss[2].mul_(self.hyp.dfl)
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


def build_small_sign_trainer(
    data_yaml: Path | str,
    nwd_weight: float = 0.5,
    nwd_c: float = 12.8,
    use_slide: bool = True,
    cb_gamma: float = 0.20,
    scale_aware: bool = False,
    scale_area_ref: float = 1024.0,
) -> type[DetectionTrainer]:
    """Create a DetectionTrainer subclass attaching PA1 custom loss without altering saved checkpoints."""
    data_yaml_path = Path(data_yaml).resolve()

    class SmallSignDetectionTrainer(DetectionTrainer):
        def _setup_train(self):
            super()._setup_train()
            nc = int(self.data["nc"])
            cw_msg = "disabled"
            if cb_gamma > 0.0:
                cw = compute_train_class_weights(data_yaml_path, nc=nc, gamma=cb_gamma)
                self.model.class_weights = cw.to(self.device)
                cw_msg = f"gamma={cb_gamma:.2f}, range=[{cw.min():.3f}, {cw.max():.3f}]"

            loss_factory = partial(
                SmallSignDetectionLoss,
                nwd_weight=nwd_weight,
                nwd_c=nwd_c,
                use_slide=use_slide,
                scale_aware=scale_aware,
                scale_area_ref=scale_area_ref,
            )
            is_e2e = getattr(self.model.model[-1], "one2one_cv2", None) is not None
            criterion = E2ELoss(self.model, loss_fn=loss_factory) if is_e2e else loss_factory(self.model)
            if is_e2e and self.start_epoch:
                criterion.updates = self.start_epoch - 1
                criterion.update()
            self.model.criterion = criterion
            if getattr(self, "ema", None) is not None:
                # Ultralytics save_model() strips ema.criterion=None before torch.save -> vanilla .pt
                self.ema.ema.criterion = criterion

            LOGGER.info(
                f"[PA1 Loss] Attached {'E2ELoss+' if is_e2e else ''}SmallSignDetectionLoss "
                f"(nwd_weight={nwd_weight}, C={nwd_c}, scale_aware={scale_aware}, "
                f"slide={use_slide}, class_weights={cw_msg})"
            )

    return SmallSignDetectionTrainer


if __name__ == "__main__":
    # Self-check: NWD math, empty-fg safety, and full YOLO26n E2E forward+backward
    from types import SimpleNamespace
    from ultralytics.nn.tasks import DetectionModel

    b_gt = torch.tensor([[100.0, 100.0, 116.0, 116.0]], dtype=torch.float32)
    b_same = b_gt.clone().requires_grad_(True)
    b_disjoint = torch.tensor([[116.0, 100.0, 132.0, 116.0]], dtype=torch.float32, requires_grad=True)

    nwd_same = bbox_nwd(b_same, b_gt, c=12.8)
    nwd_disjoint = bbox_nwd(b_disjoint, b_gt, c=12.8)
    assert torch.isclose(nwd_same, torch.ones_like(nwd_same), atol=1e-4), f"Expected 1.0, got {nwd_same}"
    assert 0.2 < float(nwd_disjoint.item()) < 0.35, f"Unexpected disjoint NWD: {nwd_disjoint}"
    (1.0 - nwd_disjoint).backward()
    assert b_disjoint.grad is not None and torch.isfinite(b_disjoint.grad).all() and b_disjoint.grad.abs().sum() > 0

    # Test full E2ELoss(SmallSignDetectionLoss) on PA1 SPD YAML with normal AND empty batch
    m = DetectionModel("configs/models/yolo26n_pa1_spd.yaml", nc=82, verbose=False).train()
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=100)
    m.class_weights = compute_train_class_weights("data/processed/data.yaml", nc=82, gamma=0.20)
    crit = E2ELoss(m, loss_fn=partial(SmallSignDetectionLoss, nwd_weight=0.5, nwd_c=12.8, use_slide=True))

    imgs = torch.randn(2, 3, 320, 320)
    preds = m(imgs)
    batch_normal = {
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[5.0], [31.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.03, 0.03], [0.2, 0.3, 0.02, 0.02]]),
    }
    loss_vec, loss_items = crit(preds, batch_normal)
    assert torch.isfinite(loss_vec).all(), f"Non-finite loss: {loss_vec}"
    loss_vec.sum().backward()

    # Empty foreground edge case
    m.zero_grad()
    preds2 = m(imgs)
    batch_empty = {
        "batch_idx": torch.zeros(0),
        "cls": torch.zeros((0, 1)),
        "bboxes": torch.zeros((0, 4)),
    }
    loss_empty, _ = crit(preds2, batch_empty)
    assert torch.isfinite(loss_empty).all(), f"Non-finite empty loss: {loss_empty}"
    loss_empty.sum().backward()

    # Self-check scale-aware adaptive weighting (12x12 small vs 160x160 large)
    sa_box_loss = SmallSignBboxLoss(reg_max=1, nwd_weight=0.25, nwd_c=6.0, scale_aware=True, scale_area_ref=1024.0)
    sa_boxes = torch.tensor([[0.0, 0.0, 12.0, 12.0], [0.0, 0.0, 160.0, 160.0]])
    sa_w = sa_box_loss._effective_nwd_weight(sa_boxes).squeeze(-1)
    assert 0.20 < float(sa_w[0]) < 0.23, f"Expected ~0.217 for 12x12 box, got {sa_w[0]}"
    assert float(sa_w[1]) < 1e-4, f"Expected ~0 for 160x160 box, got {sa_w[1]}"

    formatted_items = {k: round(float(v), 4) for k, v in loss_items.items()}
    print(
        f"[OK] Self-check passed: nwd_same={nwd_same.item():.4f}, nwd_disjoint={nwd_disjoint.item():.4f}, "
        f"sa_w=[{sa_w[0].item():.3f}, {sa_w[1].item():.6f}], "
        f"class_weights=[{m.class_weights.min():.3f}, {m.class_weights.max():.3f}], "
        f"loss_items={formatted_items}"
    )
