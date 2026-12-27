import io

from PIL import Image, ImageOps

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError

RGB = "RGB"
JPEG = "JPEG"


def shrink_photo(image: bytes, max_side: int, quality: int) -> bytes:
    """turn the photo upright and limit its long side"""
    try:
        with Image.open(io.BytesIO(image)) as opened:
            photo = ImageOps.exif_transpose(opened).convert(RGB)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ModelServiceError(ErrorCode.UNSUPPORTED_IMAGE_FORMAT) from None

    photo.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    photo.save(buffer, format=JPEG, quality=quality)

    return buffer.getvalue()
