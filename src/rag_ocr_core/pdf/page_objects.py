"""pdfium 頁面物件（圖片、路徑）畫在頁面上的外框。需要 ``pdf`` extra。"""

import pypdfium2 as pdfium

from rag_ocr_core.pdf.box import Box


def object_box(obj: pdfium.PdfObject) -> Box:
    """物件在頁面使用者空間的外框；Form XObject 裡的物件也算到它在頁面上的位置。

    pdfium 對 Form 裡的物件只給那層 Form 的座標（``get_bounds()``、``get_quad_points()`` 都是），外層放置時的
    縮放、平移與旋轉要沿 ``container`` 逐層補上。
    """
    if isinstance(obj, pdfium.PdfImage):
        corners = obj.get_quad_points()  # 斜放的圖片從四個角換算才貼合；其他物件 pdfium 不給四角
    else:
        left, bottom, right, top = obj.get_bounds()
        corners = ((left, bottom), (right, bottom), (right, top), (left, top))
    form = obj.container
    while form is not None:
        matrix = form.get_matrix()
        corners = tuple(matrix.on_point(x, y) for x, y in corners)
        form = form.container
    xs, ys = zip(*corners, strict=True)
    return min(xs), min(ys), max(xs), max(ys)
