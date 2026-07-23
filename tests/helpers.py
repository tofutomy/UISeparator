from pathlib import Path

from PIL import Image, ImageDraw


def make_ui(path: Path, size: tuple[int, int] = (192, 128)) -> Path:
    image = Image.new("RGBA", size, (18, 24, 42, 255))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (18, 16, size[0] - 18, size[1] - 16),
        radius=12,
        fill=(44, 62, 92, 255),
        outline=(104, 185, 255, 255),
        width=3,
    )
    draw.rounded_rectangle(
        (56, 78, 136, 108), radius=8, fill=(224, 126, 42, 255), outline=(255, 224, 130, 255), width=2
    )
    draw.ellipse((28, 34, 64, 70), fill=(112, 221, 165, 255))
    image.save(path)
    return path
