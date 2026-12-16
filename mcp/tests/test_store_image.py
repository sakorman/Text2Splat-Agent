import io
import pytest
from PIL import Image

from graphics_mcp.store import Store


def test_16bit_grayscale_png_preserves_bands_and_rejects_solid(tmp_path):
    store = Store(tmp_path)

    # 1. Forward 16-bit grayscale PNG
    levels = [32, 80, 144, 224]
    img16 = Image.new("I;16", (512, 512))
    pixels16 = img16.load()
    for y in range(512):
        for x in range(512):
            pixels16[x, y] = int(levels[x // 128] * 257)
    buf16 = io.BytesIO()
    img16.save(buf16, "PNG")
    raw16 = buf16.getvalue()

    asset16 = store.save_image("00000000000000000000000000000001", 0, raw16, label="参考图")
    assert asset16["name"] == "00.png"

    saved_file16 = tmp_path / "assets" / "00000000000000000000000000000001" / "00.png"
    with Image.open(saved_file16) as saved:
        bands16 = [saved.getpixel((x, 256)) for x in (64, 192, 320, 448)]
        assert bands16 == [(32, 32, 32), (80, 80, 80), (144, 144, 144), (224, 224, 224)]

    # 2. Forward 8-bit grayscale PNG control produces matching RGB values and pixel digest
    img8 = Image.new("L", (512, 512))
    pixels8 = img8.load()
    for y in range(512):
        for x in range(512):
            pixels8[x, y] = levels[x // 128]
    buf8 = io.BytesIO()
    img8.save(buf8, "PNG")
    raw8 = buf8.getvalue()

    asset8 = store.save_image("00000000000000000000000000000002", 0, raw8, label="参考图")
    saved_file8 = tmp_path / "assets" / "00000000000000000000000000000002" / "00.png"
    with Image.open(saved_file8) as saved:
        bands8 = [saved.getpixel((x, 256)) for x in (64, 192, 320, 448)]
        assert bands8 == bands16
    assert asset16["sha256"] == asset8["sha256"]

    # 3. Reverse 16-bit grayscale PNG
    rev_img16 = Image.new("I;16", (512, 512))
    rev_pixels16 = rev_img16.load()
    rev_levels = levels[::-1]
    for y in range(512):
        for x in range(512):
            rev_pixels16[x, y] = int(rev_levels[x // 128] * 257)
    rev_buf = io.BytesIO()
    rev_img16.save(rev_buf, "PNG")
    asset_rev = store.save_image("00000000000000000000000000000003", 0, rev_buf.getvalue(), label="参考图")
    assert asset_rev["sha256"] != asset16["sha256"]

    # 4. Truly solid 16-bit PNG is rejected with original error
    solid16 = Image.new("I;16", (512, 512))
    solid_pixels = solid16.load()
    for y in range(512):
        for x in range(512):
            solid_pixels[x, y] = int(32 * 257)
    solid_buf = io.BytesIO()
    solid16.save(solid_buf, "PNG")
    with pytest.raises(ValueError, match="参考图整张为纯色，缺少可见的物件细节。请重新生成。"):
        store.save_image("00000000000000000000000000000004", 0, solid_buf.getvalue(), label="参考图")
