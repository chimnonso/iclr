note_templates = {
    'mel': [
        "Patient presents with a dark, irregular lesion on the {localization}. Suspicion of melanoma.",
        "Lesion on the {localization} shows asymmetry, uneven borders, and color variation. Possible melanoma.",
        "Rapidly changing pigmented lesion noted on the {localization}. High concern for melanoma."
    ],
    'nv': [
        "Benign nevus observed on the {localization}. No signs of malignancy.",
        "Symmetric lesion with uniform pigmentation on the {localization}. Likely a common nevus.",
        "Stable mole on the {localization} with no recent changes. Diagnosis: nevus."
    ],
    'bcc': [
        "Pearly lesion with rolled borders on the {localization}. Suspected basal cell carcinoma.",
        "Ulcerated lesion on the {localization} with telangiectasia. Possible BCC.",
        "Slow-growing nodule on the {localization} with central crusting. Likely basal cell carcinoma."
    ],
    'akiec': [
        "Scaly patch on the {localization} with erythema and crusting. Possible actinic keratosis.",
        "Hyperkeratotic lesion on sun-exposed {localization}. Concern for AKIEC.",
        "Rough, thickened area on the {localization}. Likely actinic keratosis evolving into carcinoma."
    ],
    'df': [
        "Firm, dome-shaped nodule on the {localization}. Likely dermatofibroma.",
        "Pigmented papule on the {localization} with central dimpling. Diagnosis: dermatofibroma.",
        "Stable lesion on the {localization} with fibrous texture. Suggests dermatofibroma."
    ],
    'vasc': [
        "Red, vascular lesion on the {localization}. Likely cherry angioma.",
        "Cluster of dilated blood vessels noted on the {localization}. Diagnosis: vascular lesion.",
        "Bright red papule on the {localization}. Consistent with angioma."
    ],
    'seborrheic_keratosis': [
        "Waxy, stuck-on lesion on the {localization}. Diagnosis: seborrheic keratosis.",
        "Hyperpigmented plaque with keratin pearls on the {localization}. Likely seborrheic keratosis.",
        "Thick, crusted lesion on the {localization} with no malignant features. Suggests seborrheic keratosis."
    ]
}

label_map = {
    'mel': 0,
    'nv': 1,
    'bcc': 2,
    'akiec': 3,
    'df': 4,
    'vasc': 5,
    'seborrheic_keratosis': 6
}