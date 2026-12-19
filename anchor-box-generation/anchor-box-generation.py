import numpy as np

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    # Computing the stride gives us how many feature anchor boxes are there
    # It will be feature_size * feature_size grids for the anchors
    # stride denotes the size of one grid
    stride = image_size / feature_size
    
    # For each grid cell i, j -> compute center in image coordinates and draw anchor boxes from there and store it in an output list
    output = []
    def get_boxes(center: list[float]):
        boxes = []
        cx, cy = center
        for scale in scales:
            for asp in aspect_ratios:
                box_width = scale * np.sqrt(asp)
                box_height = scale / np.sqrt(asp)
                box_coordinates = [cx - (box_width / 2), cy - (box_height / 2), cx + (box_width / 2), cy + (box_height / 2)]
                boxes.append(box_coordinates)
        return boxes

    for i in range(feature_size):
        for j in range(feature_size):
            output.extend(get_boxes([
                (j + 0.5) * stride,
                (i + 0.5) * stride
            ]))
    return output