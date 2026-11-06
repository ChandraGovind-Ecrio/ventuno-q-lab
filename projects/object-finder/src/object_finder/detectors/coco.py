"""COCO-80 class names and free-text query mapping for closed-vocabulary models."""
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
_IDS = {n: i for i, n in enumerate(COCO_NAMES)}

# COCO has "cup" but no "mug", "tv" but no "monitor".
COCO_SYNONYMS = {
    "mug": "cup", "coffee mug": "cup",
    "monitor": "tv", "screen": "tv", "television": "tv", "tv monitor": "tv",
    "sofa": "couch", "phone": "cell phone", "cellphone": "cell phone", "mobile phone": "cell phone",
    "plant": "potted plant", "table": "dining table", "desk": "dining table",
    "computer mouse": "mouse", "bag": "handbag", "human": "person",
}


def canonical(query: str) -> str:
    q = query.strip().lower()
    return COCO_SYNONYMS.get(q, q)


def coco_class_ids(queries) -> tuple[list[int], list[str]]:
    """-> (sorted unique class ids, queries that map to no COCO class)."""
    ids, unmapped = set(), []
    for q in queries:
        c = canonical(q)
        if c in _IDS:
            ids.add(_IDS[c])
        else:
            unmapped.append(q)
    return sorted(ids), unmapped
