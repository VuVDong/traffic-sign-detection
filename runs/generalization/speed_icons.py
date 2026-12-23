"""Generate numbered training symbols. The source training split lacks verified 10 km/h crops."""
import cv2
import numpy as np

SPEED_IDS = {10: 57, 20: 61, 30: 62, 40: 2, 50: 39, 60: 12, 70: 40, 80: 41, 90: 63, 100: 58, 110: 59, 120: 60}


def speed_icons():
    for speed, c in SPEED_IDS.items():
        for j, font in enumerate((cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX)):
            icon = np.zeros((160, 160, 4), np.uint8)
            cv2.circle(icon, (80, 80), 79, (18, 20, 194, 255), -1, cv2.LINE_AA)
            cv2.circle(icon, (80, 80), 62 + j * 2, (244, 244, 244, 255), -1, cv2.LINE_AA)
            text = str(speed).rstrip("0")
            thick = (10, 6, 4)[j]
            (w, h), _ = cv2.getTextSize(text, font, 3., thick)
            digits = np.full((h + 2 * thick, w + thick), 244, np.uint8)
            cv2.putText(digits, text, (thick // 2, h + thick // 2), font, 3., 15, thick, cv2.LINE_AA)
            dark = np.where(digits < 200)
            digits = digits[dark[0].min():dark[0].max()+1, dark[1].min():dark[1].max()+1]
            w = 42 if speed < 100 else 30
            gap = 6
            start = 80 - ((w + gap) * len(str(speed)) - gap) // 2
            width = (w + gap) * len(text) - gap
            if text == "1":
                width -= 6
            area = icon[49:111, start:start+width, :3]
            area[:] = np.minimum(area, cv2.resize(digits, (width, 62), interpolation=cv2.INTER_AREA)[:, :, None])
            # OpenCV's slashed zero differs from the digits printed on the signs.
            for k in range(len(text), len(str(speed))):
                x = start + k * (w + gap) + w // 2
                cv2.ellipse(icon, (x, 80), (w//2, 31), 0, 0, 360, (15, 15, 15, 255), -1, cv2.LINE_AA)
                cv2.ellipse(icon, (x, 80), (w//2 - 7 - j, 23 - j), 0, 0, 360, (244, 244, 244, 255), -1, cv2.LINE_AA)
            yield f"speed_{speed}_{j}", c, icon


if __name__ == "__main__":
    icons = list(speed_icons())
    assert len(icons) == 36 and len(set(SPEED_IDS.values())) == 12
    assert all(im.shape == (160, 160, 4) and im[0, 0, 3] == 0 and im[80, 80, 3] == 255
               for _, _, im in icons)
