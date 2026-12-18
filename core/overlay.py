import cv2


def draw_scoreboard(frame, text, position="top-right", bg_alpha=0.5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    color = (255, 255, 255)

    text_width, text_height = cv2.getTextSize(
        text, font, font_scale, thickness
    )[0]
    padding = 10
    margin = 70

    if position == "top-right":
        x = frame.shape[1] - text_width - padding - margin
        y = padding + margin + text_height
    elif position == "top-left":
        x = padding + margin
        y = padding + margin + text_height
    elif position == "bottom-right":
        x = frame.shape[1] - text_width - padding - margin
        y = frame.shape[0] - padding - margin
    else:
        x = padding + margin
        y = frame.shape[0] - padding - margin

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + padding),
        (0, 0, 0),
        -1,
    )
    output = cv2.addWeighted(
        overlay, bg_alpha, frame, 1 - bg_alpha, 0
    )
    cv2.putText(
        output, text, (x, y), font, font_scale,
        color, thickness, cv2.LINE_AA
    )
    return output


def apply_logo(frame, config):
    # Tetap menggunakan implementasi burn-in logo yang sudah ada.
    from core import logo

    return logo.burn_in_logo(
        frame,
        config.logo_path,
        width_ratio=config.logo_width_ratio,
        position=config.logo_position,
        margin=config.logo_margin,
        opacity=config.logo_opacity,
    )
