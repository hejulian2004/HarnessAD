import numpy as np
from scipy import ndimage

def high_response_boxes(episode, observation):
    if (observation.get('input_scope') != 'full_image'
            or observation.get('image_id') != observation.get('root_image_id')):
        return []
    scores = episode.array(observation['heatmap_id'], 'heatmap')
    valid = episode.array(observation['valid_id'], 'valid')
    if scores.ndim != 2 or valid.shape != scores.shape or valid.dtype != bool:
        return []
    usable = valid & np.isfinite(scores)
    values = scores[usable]
    if not values.size:
        return []
    lowest, highest = float(values.min()), float(values.max())
    if lowest == highest:
        return []

    high = usable & (scores >= .25 * lowest + .75 * highest)
    regions, count = ndimage.label(high, structure=np.ones((3, 3), dtype=bool))
    peaks = np.full(count + 1, -np.inf)
    np.maximum.at(peaks, regions[high], scores[high])

    height, width = scores.shape
    short_edge = min(height, width)
    margin = min(max(2, short_edge // 20), short_edge // 3)
    boxes = []
    for _ in range(min(count, 3)):
        region = int(peaks.argmax())
        peaks[region] = -np.inf
        pixels = regions == region
        rows = np.flatnonzero(pixels.any(axis=1))
        cols = np.flatnonzero(pixels.any(axis=0))
        x1, y1, x2, y2 = int(cols[0]), int(rows[0]), int(cols[-1] + 1), int(rows[-1] + 1)
        bounds = [x1, y1, x2, y2]
        if bounds == [0, 0, width, height]:
            continue
        padded = [max(0, x1 - margin), max(0, y1 - margin),
                  min(width, x2 + margin), min(height, y2 + margin)]
        boxes.append(bounds if padded == [0, 0, width, height] else padded)
    return boxes
