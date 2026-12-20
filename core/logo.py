import cv2
margin_x = 40
margin_y = 60

def burn_in_logo(
    frame,
    logo_path,
    width_ratio=0.15,
    position="top-right",
    margin=20,
    opacity=0.8
):
    logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)

    if logo is None:
        return frame

    frame_h, frame_w = frame.shape[:2]

    # Resize logo berdasarkan lebar frame
    logo_w = int(frame_w * width_ratio)
    scale = logo_w / logo.shape[1]
    logo_h = int(logo.shape[0] * scale)

    logo = cv2.resize(logo, (logo_w, logo_h))
    logo = cv2.flip(logo, 1)
    # Pisahkan RGB dan alpha
    if logo.shape[2] == 4:
        logo_rgb = logo[:, :, :3]
        alpha = logo[:, :, 3] / 255.0
    else:
        logo_rgb = logo
        alpha = None

    # Tentukan posisi
    positions = {
        "top-left": (margin_x, margin_y),
        "top-right": (
            frame_w - logo_w - margin_x,
            margin_y
        ),
        "bottom-left": (
            margin_x,
            frame_h - logo_h - margin_y
        ),
        "bottom-right": (
            frame_w - logo_w - margin_x,
            frame_h - logo_h - margin_y
        )
    }

    x, y = positions.get(position, positions["top-right"])

    # Pastikan logo tidak keluar dari frame
    if x < 0 or y < 0 or x + logo_w > frame_w or y + logo_h > frame_h:
        return frame

    roi = frame[y:y + logo_h, x:x + logo_w]

    if alpha is not None:
        alpha = (alpha * opacity)[:, :, None]

        blended = (
            roi.astype(float) * (1 - alpha)
            + logo_rgb.astype(float) * alpha
        )

        frame[y:y + logo_h, x:x + logo_w] = blended.astype("uint8")
    else:
        cv2.addWeighted(
            logo_rgb, opacity,
            roi, 1 - opacity,
            0, roi
        )

    return frame
