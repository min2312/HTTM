"""Prompt templates, class lists, and CLIP paper reference benchmarks (arXiv:2103.00020 §3.1.4)."""

# Bộ 80 mẫu câu ImageNet chính thức của OpenAI CLIP (Prompt_Engineering_for_ImageNet.ipynb)
OPENAI_80_TEMPLATES = [
    "a bad photo of a {}.",
    "a photo of many {}.",
    "a sculpture of a {}.",
    "a photo of the hard to see {}.",
    "a low resolution photo of the {}.",
    "a rendering of a {}.",
    "graffiti of a {}.",
    "a bad photo of the {}.",
    "a cropped photo of the {}.",
    "a tattoo of a {}.",
    "the embroidered {}.",
    "a photo of a hard to see {}.",
    "a bright photo of a {}.",
    "a photo of a clean {}.",
    "a photo of a dirty {}.",
    "a dark photo of the {}.",
    "a drawing of a {}.",
    "a photo of my {}.",
    "the plastic {}.",
    "a photo of the cool {}.",
    "a close-up photo of a {}.",
    "a black and white photo of the {}.",
    "a painting of the {}.",
    "a painting of a {}.",
    "a pixelated photo of a {}.",
    "a sculpture of the {}.",
    "a bright photo of the {}.",
    "a cropped photo of a {}.",
    "a plastic {}.",
    "a photo of the dirty {}.",
    "a jpeg corrupted photo of a {}.",
    "a blurry photo of the {}.",
    "a photo of the {}.",
    "a good photo of the {}.",
    "a rendering of the {}.",
    "a {} in a video game.",
    "a photo of one {}.",
    "a doodle of a {}.",
    "a close-up photo of the {}.",
    "a photo of a {}.",
    "the origami {}.",
    "the {} in a video game.",
    "a sketch of a {}.",
    "a doodle of the {}.",
    "a origami {}.",
    "a low resolution photo of a {}.",
    "the toy {}.",
    "a rendition of the {}.",
    "a photo of the clean {}.",
    "a photo of a large {}.",
    "a rendition of a {}.",
    "a photo of a nice {}.",
    "a photo of a weird {}.",
    "a blurry photo of a {}.",
    "a cartoon {}.",
    "art of a {}.",
    "a sketch of the {}.",
    "a embroidered {}.",
    "a pixelated photo of a {}.",
    "itap of the {}.",
    "a jpeg corrupted photo of a {}.",
    "a good photo of a {}.",
    "a plushie {}.",
    "a photo of the nice {}.",
    "a photo of the small {}.",
    "a photo of the weird {}.",
    "the cartoon {}.",
    "art of the {}.",
    "a drawing of the {}.",
    "a photo of the large {}.",
    "a black and white photo of a {}.",
    "the plushie {}.",
    "a dark photo of a {}.",
    "itap of a {}.",
    "graffiti of the {}.",
    "a toy {}.",
    "itap of my {}.",
    "a photo of a cool {}.",
    "a photo of a small {}.",
    "a tattoo of the {}.",
]
assert len(OPENAI_80_TEMPLATES) == 80

# 3 mức Prompt Engineering chuẩn Mục 3.1.4 (dùng cho TN3 trên COCO 10 lớp & Web Demo)
PROMPT_SETS = {
    "Label only": ["{}"],
    "A photo of a {}.": ["A photo of a {}."],
    "Ensemble 80 templates (OpenAI)": OPENAI_80_TEMPLATES,
}

# 10 lớp đơn nhãn sạch MS COCO 2017 (Kịch bản đối chứng Source 2 — COCO 10 lớp)
COCO10_CLASSES = [
    "airplane",
    "bus",
    "cat",
    "dog",
    "elephant",
    "giraffe",
    "pizza",
    "train",
    "zebra",
    "sheep",
]

# 3 lớp trùng lặp tự nhiên giữa COCO 10 lớp với STL-10 và CIFAR-10 (Natural Distribution Shift)
SHIFT_OVERLAP_CLASSES = ["airplane", "cat", "dog"]
STL10_TO_COCO10_MAP = {0: 0, 3: 2, 5: 3}
CIFAR10_TO_COCO10_MAP = {0: 0, 3: 2, 5: 3}

# 102 lớp chuẩn của Oxford Flowers102
FLOWERS102_CLASSES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea", "english marigold",
    "tiger lily", "moon orchid", "bird of paradise", "monkshood", "globe thistle",
    "snapdragon", "colt's foot", "king protea", "spear thistle", "yellow iris",
    "globe-flower", "purple coneflower", "peruvian lily", "balloon flower", "giant white arum lily",
    "fire lily", "pincushion flower", "fritillary", "red ginger", "grape hyacinth",
    "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
    "carnation", "garden phlox", "love in the mist", "mexican aster", "alpine sea holly",
    "ruby-lipped cattleya", "cape flower", "great masterwort", "siam tulip", "lenten rose",
    "barbeton daisy", "daffodil", "sword lily", "poinsettia", "bolero deep blue",
    "wallflower", "marigold", "buttercup", "oxeye daisy", "common dandelion",
    "petunia", "wild pansy", "primula", "sunflower", "pelargonium",
    "bishop of llandaff", "gaura", "geranium", "orange dahlia", "pink-yellow dahlia",
    "cautleya spicata", "japanese anemone", "black-eyed susan", "silverbush", "californian poppy",
    "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy",
    "gazania", "azalea", "water lily", "rose", "thorn apple",
    "morning glory", "passion flower", "lotus", "toad lily", "anthurium",
    "frangipani", "clematis", "hibiscus", "columbine", "desert-rose",
    "tree mallow", "magnolia", "cyclamen", "watercress", "canna lily",
    "hippeastrum", "bee balm", "ball moss", "foxglove", "bougainvillea",
    "camellia", "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
]

# Prompt chuyên biệt theo miền cho từng tập đánh giá (CLIP §3.1.4)
DATASET_TEMPLATES = {
    "cifar10": OPENAI_80_TEMPLATES,
    "cifar100": OPENAI_80_TEMPLATES,
    "stl10": OPENAI_80_TEMPLATES,
    "tinyimagenet": OPENAI_80_TEMPLATES,
    "coco10": OPENAI_80_TEMPLATES,
    "stl10_shift": OPENAI_80_TEMPLATES,
    "cifar10_shift": OPENAI_80_TEMPLATES,
    "food101": ["a photo of {}, a type of food.", "a photo of a {}."],
    "pets": ["a photo of a {}, a type of pet."],
    "flowers102": ["a photo of a {}, a type of flower."],
    "mnist": ["a photo of the number: \"{}\"."],
    "eurosat": ["a centered satellite photo of {}."],
    "gtsrb": [
        "a zoomed in photo of a \"{}\" traffic sign.",
        "a centered photo of a \"{}\" traffic sign.",
        "a close up photo of a \"{}\" traffic sign.",
    ],
    "dtd": ["{} texture.", "a photo of a {} texture."],
}

# Tiền tố truy xuất theo Phụ lục E.1 bài báo CLIP
RETRIEVAL_TEXT_PREFIX = "a photo of "

# Số liệu đối chiếu chuẩn từ bài báo CLIP (arXiv:2103.00020 — Bảng 10, Bảng 11, Bảng 13)
PAPER_RN50_BENCHMARKS = {
    "cifar10": {"zs": 75.6, "lp": 88.7, "metric": "Overall Top-1"},
    "cifar100": {"zs": 41.6, "lp": 70.3, "metric": "Overall Top-1"},
    "stl10": {"zs": 94.3, "lp": 96.6, "metric": "Overall Top-1"},
    "food101": {"zs": 81.1, "lp": 86.4, "metric": "Overall Top-1"},
    "pets": {"zs": 85.4, "lp": 88.2, "metric": "Mean per-class"},
    "flowers102": {"zs": 65.9, "lp": 96.1, "metric": "Mean per-class"},
    "mnist": {"zs": 66.4, "lp": 98.3, "metric": "Overall Top-1"},
    "eurosat": {"zs": 41.1, "lp": 95.2, "metric": "Overall Top-1"},
    "gtsrb": {"zs": 36.4, "lp": 82.4, "metric": "Overall Top-1"},
    "dtd": {"zs": 41.7, "lp": 76.4, "metric": "Overall Top-1"},
}

PAPER_TABLE13_RETRIEVAL = {
    "MSCOCO_5k": {
        "text_retrieval": {"R@1": 58.4, "R@5": 81.5, "R@10": 88.1},
        "image_retrieval": {"R@1": 37.8, "R@5": 62.4, "R@10": 72.2},
    },
    "Flickr30k_1k": {
        "text_retrieval": {"R@1": 88.0, "R@5": 98.7, "R@10": 99.4},
        "image_retrieval": {"R@1": 68.7, "R@5": 90.6, "R@10": 95.2},
    },
}


def get_templates(dataset_name):
    """Trả về danh sách prompt template theo tên tập dữ liệu."""
    key = dataset_name.lower().replace("-", "").replace(" ", "")
    return DATASET_TEMPLATES.get(key, ["a photo of a {}."])


def format_class_prompts(class_name, templates):
    """Chuẩn hóa tên lớp (thay '_' bằng dấu cách) và điền vào bộ template."""
    clean = str(class_name).replace("_", " ").strip()
    return [t.format(clean) for t in templates]
