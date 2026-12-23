"""Streamlit Side-by-Side Pure-CPU Demo — Vietnam Traffic Sign Detection (82 Classes).

Compares PyTorch FP32 baseline vs OpenVINO INT8 (Pareto Winner: YOLO26n OpenVINO INT8)
side-by-side on real Vietnamese street images and dashcam videos, with:
  - Standardized 82-class Vietnamese Unicode labels (`data/processed/classes.csv`)
  - Live FPS, Speedup multiplier, and Pre / Infer / Post / E2E latency breakdown
  - Multi-threaded Producer-Consumer + OpenVINO AsyncInferQueue video streaming (>30 FPS CPU)
  - Embedded 27-configuration Pure-CPU Benchmark & Pareto Frontier viewer

Run:
  .venv/Scripts/streamlit.exe run src/app_streamlit.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from export_quantize import input_hw
from inference_pipeline import (
    DEFAULT_MANIFEST,
    ROOT_DIR,
    SHORT_QUEUE_REQUESTS,
    ProducerConsumerPipeline,
    build_cpu_runner,
    build_street_demo_video,
    draw_detections_vn,
    load_class_names,
    load_export_manifest,
    run_image_inference,
)

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

LEVEL_DISPLAY = {
    "pytorch_fp32": "PyTorch FP32",
    "onnx_fp32": "ONNX FP32",
    "openvino_fp16": "OpenVINO FP16",
    "onnx_int8": "ONNX INT8",
    "openvino_int8": "OpenVINO INT8",
    "openvino_int8_mixed": "OV INT8 Mixed",
}

MODEL_DISPLAY = {
    "video_selected": "Video thử nghiệm · PA1 INT8 + xác minh FP16 · Bản chọn trên mẫu phát triển",
    "video_verified": "Video thử nghiệm · PA1 INT8 + xác minh FP16 · Giữ nguyên lớp",
    "yolo26n": "YOLO26n (Pareto Winner — NMS-free, DFL-free)",
    "yolo26s": "YOLO26s (Small — NMS-free, DFL-free)",
    "yolo11n": "YOLO11n (Baseline — NMS + DFL)",
    "yolo11s": "YOLO11s (Baseline Small — NMS + DFL)",
    "yolo26n_pa1v2_p2p5": "YOLO26n-P2P5 (PA1 v2 — 4-scale P2-P5)",
}

DASHCAM_CLIPS = {
    "MOVI0023_056-070s.mp4": "Biển hai bên đường dưới cầu",
    "MOVI0024_031-045s.mp4": "Bốn biển trên một cột, ánh đèn chói",
    "MOVI0026_033-047s.mp4": "Biển cấm rẽ và cấm đỗ giữa phố",
    "MOVI0050_044-058s.mp4": "Các biển ven đường liên tiếp",
    "MOVI0051_115-129s.mp4": "Cấm rẽ trái và nhường đường khi xe rẽ",
    "MOVI0057_040-054s.mp4": "Cụm biển cấm cạnh đèn giao thông",
}


@st.cache_data
def get_manifest() -> dict[str, Any]:
    manifest = load_export_manifest(DEFAULT_MANIFEST)
    for key, filename in (("video_verified", "video_candidate.json"), ("video_selected", "video_selected.json")):
        candidate = ROOT_DIR / "runs/generalization" / filename
        if candidate.is_file():
            manifest[key] = load_export_manifest(candidate)[key]
    return manifest


@st.cache_data
def get_class_names() -> dict[int, dict[str, str]]:
    return load_class_names()


@st.cache_data
def list_curated_test_images(limit: int = 24) -> list[tuple[str, str]]:
    """Rank street images by annotation count and the number of small signs at 640."""
    img_dir = ROOT_DIR / "data" / "processed" / "test" / "images"
    lbl_dir = ROOT_DIR / "data" / "processed" / "test" / "labels"
    if not img_dir.exists():
        return []

    manifest = pd.read_csv(img_dir.parents[1] / "split_manifest.csv", dtype={"stem": str})
    sizes = {row.stem: (row.new_w, row.new_h) for row in manifest.itertuples() if row.split == "test"}
    scored = []
    for p in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{p.stem}.txt"
        lines = [ln.split() for ln in lp.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if any(len(ln) != 5 for ln in lines):
            raise ValueError(f"Nhãn không đúng định dạng YOLO trong {lp.name}")
        if not lines:
            continue
        areas = [float(x[3]) * float(x[4]) for x in lines]
        if max(areas) > 0.25:
            continue
        w, h = sizes[p.stem]
        scale = 640 / max(w, h)
        n_small = sum(1 for a in areas if a * w * h * scale**2 < 32**2)
        scored.append((len(lines) + n_small, min(areas), p, len(lines), n_small))

    scored.sort(key=lambda x: (-x[0], x[1], x[2].name))
    picks = scored[:limit]
    return [(f"{p.name} ({count} nhãn, {small} biển nhỏ)", str(p)) for _, _, p, count, small in picks]


@st.cache_resource(scope="session")
def get_sync_runner(model_name: str, level: str):
    runner, meta = build_cpu_runner(model_name, level, manifest=get_manifest())
    # Warm up 1 dummy frame so first interactive click reflects steady-state CPU latency
    dummy = np.zeros((1, 3, *input_hw(meta["imgsz"])), dtype=np.float32)
    runner.infer(dummy)
    return runner, meta


@st.cache_resource(scope="session")
def get_video_pipeline(model_name: str, level: str, async_ov: bool, conf: float, short_queue: bool, tiled: bool):
    tuned = short_queue and async_ov and model_name in SHORT_QUEUE_REQUESTS and level == "openvino_int8"
    return ProducerConsumerPipeline(
        model_name=model_name,
        level=level,
        conf_thres=conf,
        async_ov=async_ov,
        num_requests=SHORT_QUEUE_REQUESTS[model_name] if tuned else None,
        queue_size=1 if tuned else 16,
        tiled=tiled,
        manifest=get_manifest(),
    )


def _detections_dataframe(res, names: dict[int, dict[str, str]], lang: str = "vn") -> pd.DataFrame:
    rows = []
    for (x1, y1, x2, y2), sc, cid in zip(res.boxes, res.scores, res.class_ids):
        bw, bh = max(0.0, float(x2 - x1)), max(0.0, float(y2 - y1))
        area = bw * bh * (640 / max(res.frame_bgr.shape[:2])) ** 2
        bucket = "Nhỏ (<32²)" if area < 32 * 32 else ("Trung bình" if area < 96 * 96 else "Lớn (≥96²)")
        info = names.get(int(cid), {"en": str(cid), "vn": str(cid)})
        rows.append(
            {
                "ID": int(cid),
                "Biển báo": info.get(lang, info["vn"]),
                "Tin cậy": f"{sc:.1%}",
                "Box gốc (px)": f"{bw:.0f}×{bh:.0f}",
                "Nhóm @640": bucket,
            }
        )
    return pd.DataFrame(rows)


def render_image_tab(
    left_model: str,
    left_level: str,
    right_model: str,
    right_level: str,
    conf_thres: float,
    lang: str,
) -> None:
    names = get_class_names()
    src_mode = st.radio(
        "Nguồn ảnh kiểm thử",
        ["Ảnh đường phố (tập test đã xử lý)", "Tải ảnh lên từ máy (.jpg / .png)"],
        horizontal=True,
    )

    frame_bgr: np.ndarray | None = None
    caption_name = ""
    if src_mode.startswith("Ảnh đường phố"):
        curated = list_curated_test_images(30)
        if not curated:
            st.error("Không tìm thấy ảnh trong `data/processed/test/images/`.")
            return
        labels = [c[0] for c in curated]
        idx = st.selectbox("Chọn ảnh đường phố Việt Nam (tập test đã xử lý)", range(len(labels)), format_func=lambda i: labels[i])
        img_path = Path(curated[idx][1])
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            raise ValueError(f"Không đọc được ảnh {img_path.name}")
        caption_name = img_path.name
    else:
        up = st.file_uploader("Tải ảnh đường phố / dashcam", type=["jpg", "jpeg", "png"])
        if up is not None:
            buf = np.frombuffer(up.read(), dtype=np.uint8)
            frame_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
            if frame_bgr is None:
                st.error("Tệp tải lên không phải ảnh hợp lệ hoặc bị hỏng. Vui lòng thử ảnh khác.")
                return
            caption_name = up.name

    if frame_bgr is None:
        st.info("Vui lòng chọn hoặc tải lên một ảnh để chạy đối chứng Side-by-Side thuần CPU.")
        return

    with st.spinner("Đang suy luận thuần CPU (batch_size = 1)..."):
        runner_l, meta_l = get_sync_runner(left_model, left_level)
        runner_r, meta_r = get_sync_runner(right_model, right_level)

        res_l = run_image_inference(runner_l, frame_bgr, imgsz=meta_l["imgsz"], conf_thres=conf_thres)
        res_r = run_image_inference(runner_r, frame_bgr, imgsz=meta_r["imgsz"], conf_thres=conf_thres)

    fps_l = 1000.0 / max(1e-3, res_l.t_e2e_ms)
    fps_r = 1000.0 / max(1e-3, res_r.t_e2e_ms)
    speedup = res_l.t_e2e_ms / max(1e-3, res_r.t_e2e_ms)
    size_change_pct = (meta_r["size_mb"] / max(1e-6, meta_l["size_mb"]) - 1.0) * 100.0

    # Top KPI strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Trái: {left_model.upper()} ({LEVEL_DISPLAY[left_level]})", f"{res_l.t_e2e_ms:.1f} ms",
              f"{fps_l:.1f} FPS", delta_color="off", delta_arrow="off")
    c2.metric(
        f"Phải: {right_model.upper()} ({LEVEL_DISPLAY[right_level]})",
        f"{res_r.t_e2e_ms:.1f} ms",
        f"{fps_r:.1f} FPS ({speedup:.2f}× bên trái)",
        delta_color="off", delta_arrow="off",
    )
    c3.metric(
        "Dung lượng mô hình (Phải vs Trái)",
        f"{meta_r['size_mb']:.2f} MiB".replace(".", ","),
        f"{size_change_pct:+.1f}% so với {meta_l['size_mb']:.2f} MiB".replace(".", ","),
        delta_color="inverse",
    )
    c4.metric("Số biển phát hiện (Phải / Trái)", f"{len(res_r.boxes)} / {len(res_l.boxes)}",
              f"Ảnh: {caption_name}", delta_color="off", delta_arrow="off")

    # Side-by-side annotated frames
    vis_l = draw_detections_vn(
        frame_bgr,
        res_l.boxes,
        res_l.scores,
        res_l.class_ids,
        names,
        lang=lang,
        hud_lines=[
            f"{left_model.upper()} | {LEVEL_DISPLAY[left_level]} ({meta_l['size_mb']:.2f} MiB)",
            f"E2E: {res_l.t_e2e_ms:.1f} ms ({fps_l:.1f} FPS) | Post: {res_l.t_post_ms:.2f} ms",
        ],
    )
    vis_r = draw_detections_vn(
        frame_bgr,
        res_r.boxes,
        res_r.scores,
        res_r.class_ids,
        names,
        lang=lang,
        hud_lines=[
            f"{right_model.upper()} | {LEVEL_DISPLAY[right_level]} ({meta_r['size_mb']:.2f} MiB)",
            f"E2E: {res_r.t_e2e_ms:.1f} ms ({fps_r:.1f} FPS) | Post: {res_r.t_post_ms:.2f} ms",
        ],
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(f"#### Trái · `{left_model.upper()}` — {LEVEL_DISPLAY[left_level]}")
        st.image(cv2.cvtColor(vis_l, cv2.COLOR_BGR2RGB), width="stretch")
    with col_r:
        st.markdown(f"#### Phải · `{right_model.upper()}` — {LEVEL_DISPLAY[right_level]}")
        st.image(cv2.cvtColor(vis_r, cv2.COLOR_BGR2RGB), width="stretch")

    # Latency breakdown comparison table
    st.markdown("#### Phân rã độ trễ thuần CPU (`batch_size = 1`)")
    lat_df = pd.DataFrame(
        [
            {
                "Nhánh": "Trái (Đối chứng)",
                "Mô hình": left_model,
                "Engine": LEVEL_DISPLAY[left_level],
                "NMS-free": "Có" if runner_l.nms_free and not runner_l.reclassify else "Không (NMS)",
                "MiB": meta_l["size_mb"],
                "T_pre (ms)": round(res_l.t_pre_ms, 2),
                "T_infer (ms)": round(res_l.t_infer_ms, 2),
                "T_post (ms)": round(res_l.t_post_ms, 2),
                "T_e2e (ms)": round(res_l.t_e2e_ms, 2),
                "FPS": round(fps_l, 2),
                "Số biển": len(res_l.boxes),
            },
            {
                "Nhánh": "Phải (So sánh)",
                "Mô hình": right_model,
                "Engine": LEVEL_DISPLAY[right_level],
                "NMS-free": "Có" if runner_r.nms_free and not runner_r.reclassify else "Không (NMS)",
                "MiB": meta_r["size_mb"],
                "T_pre (ms)": round(res_r.t_pre_ms, 2),
                "T_infer (ms)": round(res_r.t_infer_ms, 2),
                "T_post (ms)": round(res_r.t_post_ms, 2),
                "T_e2e (ms)": round(res_r.t_e2e_ms, 2),
                "FPS": round(fps_r, 2),
                "Số biển": len(res_r.boxes),
            },
        ]
    )
    st.dataframe(lat_df, width="stretch", hide_index=True)

    # Detailed detected signs tables
    dc_l, dc_r = st.columns(2)
    with dc_l:
        st.markdown("**Danh sách biển báo — Nhánh Trái**")
        df_l = _detections_dataframe(res_l, names, lang=lang)
        if len(df_l):
            st.dataframe(df_l, width="stretch", hide_index=True)
        else:
            st.caption("Không có biển nào vượt ngưỡng tin cậy.")
    with dc_r:
        st.markdown("**Danh sách biển báo — Nhánh Phải**")
        df_r = _detections_dataframe(res_r, names, lang=lang)
        if len(df_r):
            st.dataframe(df_r, width="stretch", hide_index=True)
        else:
            st.caption("Không có biển nào vượt ngưỡng tin cậy.")


def _run_video_branch(
    video_path: Path,
    model_name: str,
    level: str,
    async_ov: bool,
    conf_thres: float,
    max_frames: int,
    lang: str,
    img_slot: Any,
    status_slot: Any,
    render_every: int,
    short_queue: bool,
    tiled: bool = False,
) -> dict[str, Any]:
    """Stream video through ProducerConsumerPipeline while updating a live preview slot cleanly."""
    pipe = get_video_pipeline(model_name, level, async_ov, conf_thres, short_queue, tiled)
    names = get_class_names()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(total_frames, max_frames) if max_frames > 0 and total_frames else total_frames

    def gen():
        cnt = 0
        while True:
            if max_frames > 0 and cnt >= max_frames:
                break
            ok, fr = cap.read()
            if not ok:
                break
            cnt += 1
            yield fr

    n_done = 0
    total_dets = 0
    t_start = time.perf_counter()

    stream = pipe.stream_frames(gen())
    try:
        for res in stream:
            n_done += 1
            total_dets += len(res.boxes)
            if n_done == 1 or n_done % render_every == 0 or n_done == target_frames:
                elapsed = max(1e-6, time.perf_counter() - t_start)
                cur_fps = n_done / elapsed
                hud = [
                    f"{model_name.upper()} | {LEVEL_DISPLAY[level]} ({'Async nreq=' + str(pipe.num_requests) if pipe.use_async_ov else 'Sync'})",
                    f"Frame {n_done}/{target_frames} | Live: {cur_fps:.1f} FPS | Biển: {len(res.boxes)}",
                ]
                last_vis = draw_detections_vn(res.frame_bgr, res.boxes, res.scores, res.class_ids, names, lang=lang, hud_lines=hud)
                img_slot.image(cv2.cvtColor(last_vis, cv2.COLOR_BGR2RGB), width="stretch")
                status_slot.caption(f"Đang chạy: {n_done}/{target_frames} khung hình | Tốc độ luồng: **{cur_fps:.1f} FPS**")
    finally:
        stream.close()
        cap.release()

    wall = max(1e-6, time.perf_counter() - t_start)
    if not n_done or (target_frames > 0 and total_frames > 0 and n_done < target_frames):
        raise ValueError(f"Video chỉ đọc được {n_done}/{target_frames} khung hình.")
    status_slot.caption(f"Đang đo lại cùng {n_done} khung hình, tắt vẽ và hiển thị…")
    headless = pipe.process_video(video_path, max_frames=n_done, draw=False)
    if headless["frames"] != n_done:
        raise ValueError("Hai lượt đo đọc được số khung hình khác nhau.")
    status_slot.success(
        f"{n_done} khung hình · Pipeline **{headless['throughput_fps']:.2f} FPS** · "
        f"Xử lý kèm xem trước {n_done / wall:.1f} FPS"
    )
    return {
        "model": model_name,
        "level": level,
        "async": pipe.use_async_ov,
        "nreq": pipe.num_requests,
        "queue_size": pipe.queue_size,
        "size_mb": pipe.size_mb,
        "frames": n_done,
        "total_dets": total_dets,
        "pipeline_fps": headless["throughput_fps"],
        "latency_ms": headless["latency_mean_ms"],
        "p95_ms": headless["latency_p95_ms"],
    }


def render_video_tab(
    left_model: str,
    left_level: str,
    right_model: str,
    right_level: str,
    conf_thres: float,
    lang: str,
    async_ov: bool,
) -> None:
    demo_dir = ROOT_DIR / "reports" / "demo"
    clips = {
        f"{path.stem.split('_')[0]} · {scene}": path
        for filename, scene in DASHCAM_CLIPS.items()
        if (path := demo_dir / "dashcam" / filename).is_file()
    }
    local = "Camera hành trình ban đêm"
    course = "Thao trường lái xe ban ngày"
    course_files = {
        title: path for title, filename in (
            ("Giao lộ có ba biển · 00:46–00:56 · 300 khung", "course_046-056s.mp4"),
            ("Hai biển rẽ phải · 00:36–00:42 · 180 khung", "course_036-042s.mp4"),
            ("Toàn tuyến · 02:36 · 4.686 khung", "course.mp4"),
        ) if (path := demo_dir / "course" / filename).is_file()
    }
    synthetic = "Video mẫu tổng hợp từ 36 ảnh test (216 khung hình)"
    upload = "Tải video dashcam lên (.mp4 / .avi / .mov)"
    modes = [local, upload, synthetic] if clips else [synthetic, upload]
    if course_files:
        modes.insert(1 if clips else 0, course)
    v_mode = st.radio("Nguồn video dashcam", modes, horizontal=True)

    video_path: Path | None = None
    up_vid = None
    if v_mode == local:
        if len(clips) < len(DASHCAM_CLIPS):
            st.warning(f"Chỉ tìm thấy {len(clips)}/{len(DASHCAM_CLIPS)} đoạn trong reports/demo/dashcam/.")
        selected = st.selectbox("Chọn đoạn hành trình", list(clips))
        video_path = clips[selected]
        st.caption(f"{video_path.name} · 14 giây · 1280 × 720 · Không âm thanh")
    elif v_mode == course:
        selected = st.selectbox("Chọn đoạn thao trường", list(course_files))
        video_path = course_files[selected]
        st.caption(f"{video_path.name} · 1280 × 720 · 30 FPS · Cắt giữa khung dọc, không âm thanh")
        if video_path.name == "course.mp4":
            st.info("Chạy toàn tuyến với giới hạn 0 có thể mất nhiều phút. Chọn đoạn giao lộ để xem nhanh.")
    elif v_mode == synthetic:
        demo_mp4 = demo_dir / "vietnam_street_demo.mp4"
        if not demo_mp4.exists():
            with st.spinner("Đang tạo video mẫu từ ảnh test..."):
                build_street_demo_video(demo_mp4)
        video_path = demo_mp4
    else:
        up_vid = st.file_uploader("Tải lên video dashcam", type=["mp4", "avi", "mov"])

    col_opt1, col_opt2 = st.columns(2)
    recorded = v_mode in (local, course)
    max_frames = col_opt1.slider("Số khung hình chạy kiểm thử (0 = toàn bộ video)", 0, 300,
                                 0 if recorded else 96, step=1)
    render_every = col_opt2.slider("Tần suất cập nhật khung hình xem trước (UI)", 1, 8, 4)
    short_queue = False
    if async_ov and any(m in SHORT_QUEUE_REQUESTS and level == "openvino_int8"
                        for m, level in ((left_model, left_level), (right_model, right_level))):
        short_queue = st.checkbox("Rút ngắn hàng đợi cho YOLO26n và P2P5 INT8 (hàng đợi 1)",
                                  value=recorded or "video_selected" in (left_model, right_model),
                                  help="Bản PA1 thử nghiệm mới dùng 6 yêu cầu Async. Các bản còn lại dùng 4.")
    tiled = st.checkbox("Chia khung hình thành hai vùng ở nhánh phải để thử biển nhỏ",
                        help="Mỗi khung ngang được xử lý hai lần, theo hai vùng chồng lấn. FPS tính theo khung gốc.")
    if tiled:
        st.caption("Nhánh trái xem toàn ảnh. Nhánh phải ghép dự đoán từ hai vùng. Cách này có thể tăng báo nhầm và giảm FPS.")

    if video_path is None and up_vid is None:
        st.info("Vui lòng chọn hoặc tải lên một video để chạy đối chứng đa luồng Producer–Consumer.")
        return

    st.caption(
        "Chạy lần lượt từng nhánh trên CPU. Mỗi nhánh đo cùng số khung hình hai lần, "
        "một lượt xem trước và một lượt đo Pipeline FPS không vẽ. "
        "P95 tính từ lúc bắt đầu đọc khung hình đến khi trả kết quả đúng thứ tự, gồm thời gian chờ trong hàng đợi."
    )
    if v_mode == synthetic:
        st.caption("Video mẫu dùng 36 ảnh tĩnh, mỗi ảnh lặp 6 lần ở 24 FPS. Có thể tải video hành trình thật để kiểm tra chuyển động.")

    if st.button("Chạy đối chứng Video Side-by-Side (Producer–Consumer CPU)", type="primary"):
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(f"#### Trái · `{left_model.upper()}` — {LEVEL_DISPLAY[left_level]}")
            slot_img_l = st.empty()
            slot_txt_l = st.empty()
        with col_r:
            st.markdown(f"#### Phải · `{right_model.upper()}` — {LEVEL_DISPLAY[right_level]}")
            slot_img_r = st.empty()
            slot_txt_r = st.empty()

        with tempfile.TemporaryDirectory() as tmp:
            if up_vid is not None:
                suffix = Path(up_vid.name).suffix.lower()
                if suffix not in {".mp4", ".avi", ".mov"}:
                    raise ValueError("Chỉ hỗ trợ MP4, AVI và MOV.")
                video_path = Path(tmp) / ("input" + suffix)
                video_path.write_bytes(up_vid.getbuffer())
            stats_r = _run_video_branch(
                video_path, right_model, right_level, async_ov, conf_thres, max_frames, lang,
                slot_img_r, slot_txt_r, render_every, short_queue, tiled
            )
            stats_l = _run_video_branch(
                video_path, left_model, left_level, async_ov, conf_thres, max_frames, lang,
                slot_img_l, slot_txt_l, render_every, short_queue
            )
        if stats_l["frames"] != stats_r["frames"]:
            raise ValueError("Số khung hình hai nhánh khác nhau, không thể so sánh.")

        speedup = stats_r["pipeline_fps"] / max(1e-6, stats_l["pipeline_fps"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Tốc độ thuần Pipeline (Trái)", f"{stats_l['pipeline_fps']:.2f} FPS",
                  f"P95 {stats_l['p95_ms']:.1f} ms", delta_color="off", delta_arrow="off")
        m2.metric("Tốc độ thuần Pipeline (Phải)", f"{stats_r['pipeline_fps']:.2f} FPS",
                  f"{speedup:.2f}× bên trái · P95 {stats_r['p95_ms']:.1f} ms", delta_color="off", delta_arrow="off")
        m3.metric(
            "Thông lượng > 30 FPS (phải)",
            "Đạt" if stats_r["pipeline_fps"] > 30.0 else "Chưa đạt",
            f"nreq={stats_r['nreq']} ({'AsyncInferQueue' if stats_r['async'] else 'Sync'})",
            delta_color="off", delta_arrow="off",
        )

        meets_both = stats_r["pipeline_fps"] > 30 and stats_r["latency_ms"] < 33.3
        st.caption(
            f"Nhánh phải có độ trễ trung bình {stats_r['latency_ms']:.2f} ms. "
            f"{'Đạt' if meets_both else 'Chưa đạt'} đồng thời hai mục tiêu trên 30 FPS và dưới 33,3 ms mỗi khung."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Nhánh": "Trái (Đối chứng)",
                        "Mô hình": stats_l["model"],
                        "Engine": LEVEL_DISPLAY[stats_l["level"]],
                        "Async Queue": f"{stats_l['nreq']} · Q={stats_l['queue_size']}" if stats_l["async"] else "Sync",
                        "MiB": stats_l["size_mb"],
                        "Khung hình": stats_l["frames"],
                        "Pipeline FPS (thuần CPU)": round(stats_l["pipeline_fps"], 2),
                        "Trễ TB (ms)": stats_l["latency_ms"],
                        "P95 (ms)": stats_l["p95_ms"],
                        "Lượt phát hiện": stats_l["total_dets"],
                    },
                    {
                        "Nhánh": "Phải (So sánh)",
                        "Mô hình": stats_r["model"],
                        "Engine": LEVEL_DISPLAY[stats_r["level"]],
                        "Async Queue": f"{stats_r['nreq']} · Q={stats_r['queue_size']}" if stats_r["async"] else "Sync",
                        "MiB": stats_r["size_mb"],
                        "Khung hình": stats_r["frames"],
                        "Pipeline FPS (thuần CPU)": round(stats_r["pipeline_fps"], 2),
                        "Trễ TB (ms)": stats_r["latency_ms"],
                        "P95 (ms)": stats_r["p95_ms"],
                        "Lượt phát hiện": stats_r["total_dets"],
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Lượt phát hiện gồm cả đèn tín hiệu. Một biển xuất hiện ở nhiều khung được tính nhiều lần.")


def render_benchmark_tab() -> None:
    csv_p = ROOT_DIR / "reports" / "benchmark" / "cpu_benchmark_results.csv"
    pareto_p = ROOT_DIR / "reports" / "benchmark" / "pareto_frontier.png"
    quant_p = ROOT_DIR / "reports" / "benchmark" / "quantization_latency_breakdown.png"

    st.markdown("### Biểu đồ Pareto Frontier & Tác động Lượng tử hóa INT8 (27 Cấu hình Thuần CPU)")
    if pareto_p.exists():
        st.image(str(pareto_p), caption="Đường biên Pareto: mAP@50 & mAP@50-95 theo độ trễ thuần CPU (batch_size = 1)", width="stretch")
    if quant_p.exists():
        st.image(str(quant_p), caption="Phân rã độ trễ Pre/Infer/Post và mức suy giảm AP_S dưới INT8 (DFL vs DFL-free)", width="stretch")

    if csv_p.exists():
        st.markdown("### Bảng số liệu chuẩn CLI (`reports/benchmark/cpu_benchmark_results.csv`)")
        df = pd.read_csv(csv_p)
        cols = [
            "model",
            "level",
            "size_mb",
            "T_pre_ms",
            "T_infer_ms",
            "T_post_ms",
            "T_e2e_ms",
            "FPS",
            "mAP50",
            "mAP50_95",
            "AP_S",
            "delta_mAP50_vs_fp32",
            "delta_AP_S_vs_fp32",
            "is_pareto_mAP50",
        ]
        if not set(cols) <= set(df.columns) or df.duplicated(["model", "level"]).any():
            raise ValueError("Bảng benchmark thiếu cột hoặc lặp cấu hình.")
        st.caption(f"{len(df)} cấu hình · Độ trễ theo ms · Δ là chênh lệch điểm trên thang 0–1.")
        df["model"] = df["model"].replace({"yolo26n_pa1v2_p2p5": "26n-P2P5"})
        df["level"] = df["level"].replace(LEVEL_DISPLAY)
        display = df[cols].copy()
        display.columns = ["Model", "Engine", "MiB", "Pre", "Infer", "Post", "E2E", "FPS",
                           "mAP50", "50–95", "AP_S", "Δ50", "ΔS", "Pareto"]
        st.dataframe(display, width="stretch", hide_index=True,
                     column_config={"Model": st.column_config.TextColumn(width=100),
                                    "Engine": st.column_config.TextColumn(width=155)})
    else:
        st.warning("Thiếu tệp kết quả benchmark CPU.")


def main() -> None:
    st.set_page_config(
        page_title="Vietnam Traffic Sign Detection — Pure CPU Side-by-Side Demo",
        page_icon="🚦",
        layout="wide",
    )
    st.title("🚦 Phát hiện biển báo giao thông Việt Nam trên CPU")
    st.caption(
        "82 lớp biển báo Việt Nam · So sánh trực tiếp trên CPU · Kết quả tốc độ phụ thuộc cấu hình và tải của máy."
    )

    manifest = get_manifest()
    model_keys = list(manifest.keys())
    default_l_model = "yolo26n" if "yolo26n" in model_keys else model_keys[0]
    default_r_model = "yolo26n" if "yolo26n" in model_keys else model_keys[0]

    with st.sidebar:
        st.header("⚙️ Cấu hình Đối chứng CPU")
        st.markdown("**Nhánh Trái (Baseline / Đối chứng)**")
        left_model = st.selectbox(
            "Mô hình Trái",
            model_keys,
            index=model_keys.index(default_l_model),
            format_func=lambda k: MODEL_DISPLAY.get(k, k),
        )
        left_levels = list(manifest[left_model]["artifacts"].keys())
        left_level = st.selectbox(
            "Cấp độ Trái",
            left_levels,
            index=left_levels.index("pytorch_fp32") if "pytorch_fp32" in left_levels else 0,
            format_func=lambda lv: LEVEL_DISPLAY.get(lv, lv),
        )

        st.divider()
        st.markdown("**Nhánh phải (Cấu hình so sánh)**")
        right_model = st.selectbox(
            "Mô hình Phải",
            model_keys,
            index=model_keys.index(default_r_model),
            format_func=lambda k: MODEL_DISPLAY.get(k, k),
        )
        right_levels = list(manifest[right_model]["artifacts"].keys())
        right_level = st.selectbox(
            "Cấp độ Phải",
            right_levels,
            index=right_levels.index("openvino_int8") if "openvino_int8" in right_levels else 0,
            format_func=lambda lv: LEVEL_DISPLAY.get(lv, lv),
        )

        st.divider()
        verified = [m for m in dict.fromkeys((right_model, left_model)) if m in ("video_verified", "video_selected")]
        default_conf = manifest[verified[0]]["confidence"] if verified else 0.25
        conf_thres = st.slider("Ngưỡng độ tin cậy (Confidence)", 0.10, 0.85, default_conf,
                               0.025 if verified else 0.05, format="%.3f" if verified else "%.2f")
        for key in verified:
            entry = manifest[key]
            h, w = input_hw(entry["imgsz"])
            st.caption(f'{entry["detector"]} · {w} × {h} · ngưỡng thử {default_conf:.3f}. '
                       "Điểm của biển kết hợp bộ phát hiện INT8 và bộ phân loại FP16. Đèn giữ điểm gốc. "
                       "Bảng benchmark lịch sử chưa bao gồm cấu hình này.")
        lang_choice = st.radio("Ngôn ngữ nhãn biển báo", ["Tiếng Việt (82 lớp)", "English"], horizontal=True)
        lang = "vn" if lang_choice.startswith("Tiếng Việt") else "en"
        async_ov = st.checkbox("Bật OpenVINO AsyncInferQueue cho video", value=True)

        st.divider()
        st.markdown(
            "**Mốc tham chiếu mAP@50 và độ trễ**\n"
            "- `YOLO26n | OpenVINO INT8`\n"
            "- Dung lượng: **3,20 MiB**\n"
            "- `mAP@50 = 0,9152` (`AP_S = 0,6107`)\n"
            "- Đồng bộ theo CSV: **25,45 FPS**"
        )

    tab_img, tab_vid, tab_bench = st.tabs(
        [
            "🖼️ So sánh Ảnh (Side-by-Side)",
            "🎥 Video Dashcam (Producer–Consumer CPU)",
            "📊 Benchmark & Pareto Frontier (27 Cấu hình)",
        ]
    )
    with tab_img:
        render_image_tab(left_model, left_level, right_model, right_level, conf_thres, lang)
    with tab_vid:
        render_video_tab(left_model, left_level, right_model, right_level, conf_thres, lang, async_ov)
    with tab_bench:
        render_benchmark_tab()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        st.error(f"Không thể hoàn tất thao tác. {exc}")
