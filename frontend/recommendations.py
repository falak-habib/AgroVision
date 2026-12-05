
"""
Disease-specific recommendations for AgroVision.

Recommendations are selected using the model's canonical class label.
"""

RECOMMENDATIONS = {
    "Apple__Apple_scab": {
        "overview": (
            "Apple scab is a fungal disease that can cause "
            "dark, scabby lesions on leaves and fruit."
        ),
        "actions": [
            "Remove and dispose of fallen infected leaves where practical.",
            "Prune to improve airflow through the canopy.",
            "Monitor leaves and fruit for developing lesions.",
        ],
        "prevention": [
            "Maintain good orchard sanitation.",
            "Avoid overhead irrigation where possible.",
        ],
    },

    "Tomato__Early_blight": {
        "overview": (
            "Early blight is a fungal disease that commonly causes "
            "brown spots with concentric rings on older tomato leaves."
        ),
        "actions": [
            "Remove badly affected lower leaves where practical.",
            "Avoid handling healthy plants immediately after infected plants.",
            "Monitor nearby plants for similar symptoms.",
        ],
        "prevention": [
            "Water near the soil rather than wetting foliage.",
            "Maintain adequate spacing and airflow.",
            "Rotate crops where practical.",
        ],
    },


    "Apple__Black_rot": {
        "overview": (
            "Apple black rot is a fungal disease that can affect "
            "leaves, branches, and fruit."
        ),
        "actions": [
            "Remove rotting or mummified fruit from the tree and ground.",
            "Prune out dead or visibly infected branches where practical.",
            "Inspect nearby fruit and branches for further symptoms.",
        ],
        "prevention": [
            "Maintain good orchard sanitation.",
            "Remove infected plant debris before the next growing season.",
            "Choose disease-resistant varieties when planting.",
        ],
    },

    "Apple__Cedar_apple_rust": {
        "overview": (
            "Cedar apple rust is a fungal disease that can cause "
            "orange-yellow spots on apple leaves and fruit."
        ),
        "actions": [
            "Inspect leaves and fruit for developing rust symptoms.",
            "Remove severely affected fallen leaves and fruit.",
            "Seek local advice if the disease is recurring in the orchard.",
        ],
        "prevention": [
            "Choose resistant apple varieties where available.",
            "Manage nearby alternate cedar hosts where practical and permitted.",
            "Maintain good orchard sanitation.",
        ],
    },

    "Cherry_(including_sour)__Powdery_mildew": {
        "overview": (
            "Powdery mildew is a fungal disease that produces "
            "white or grey powder-like growth on plant surfaces."
        ),
        "actions": [
            "Inspect new leaves and shoots for powdery growth.",
            "Remove severely affected plant material where practical.",
            "Monitor developing leaves for further symptoms.",
        ],
        "prevention": [
            "Maintain adequate spacing and airflow.",
            "Avoid excessive nitrogen fertilization.",
            "Choose tolerant varieties where available.",
        ],
    },

    "Corn_(maize)__Cercospora_leaf_spot_Gray_leaf_spot": {
        "overview": (
            "Gray leaf spot is a fungal disease that causes "
            "elongated grey or brown lesions on corn leaves."
        ),
        "actions": [
            "Monitor lower leaves and check whether lesions are spreading.",
            "Assess disease severity across the field.",
            "Seek local agronomic advice if infection is progressing.",
        ],
        "prevention": [
            "Use resistant or tolerant corn hybrids where available.",
            "Rotate crops where practical.",
            "Manage infected crop residue according to local recommendations.",
        ],
    },

    "Corn_(maize)__Common_rust_": {
        "overview": (
            "Common rust is a fungal disease that produces "
            "rust-coloured pustules on corn leaves."
        ),
        "actions": [
            "Inspect both upper and lower leaf surfaces for rust pustules.",
            "Monitor whether symptoms are increasing across the crop.",
            "Seek local agronomic advice if infection becomes severe.",
        ],
        "prevention": [
            "Choose resistant corn hybrids where available.",
            "Monitor crops regularly during favourable disease conditions.",
        ],
    },

    "Corn_(maize)__Northern_Leaf_Blight": {
        "overview": (
            "Northern leaf blight is a fungal disease that causes "
            "long, elongated lesions on corn leaves."
        ),
        "actions": [
            "Inspect lower leaves for elongated lesions.",
            "Monitor whether lesions are spreading to upper leaves.",
            "Assess disease severity and seek local agronomic advice.",
        ],
        "prevention": [
            "Use resistant corn hybrids where available.",
            "Rotate crops where practical.",
            "Manage infected crop residue appropriately.",
        ],
    },


    "Grape__Black_rot": {
        "overview": (
            "Grape black rot is a fungal disease that can affect "
            "leaves, shoots, and berries, causing dark lesions and "
            "fruit rot."
        ),
        "actions": [
            "Remove and dispose of mummified berries and infected clusters.",
            "Inspect leaves and shoots for developing lesions.",
            "Improve airflow by managing dense vine growth.",
        ],
        "prevention": [
            "Maintain vineyard sanitation.",
            "Remove infected plant debris.",
            "Use locally recommended resistant varieties where available.",
        ],
    },

    "Grape__Esca_(Black_Measles)": {
        "overview": (
            "Esca is a grapevine trunk disease complex that can cause "
            "leaf discoloration, wood damage, and fruit symptoms."
        ),
        "actions": [
            "Mark affected vines and monitor their symptoms.",
            "Remove severely affected wood where appropriate.",
            "Seek advice from a local viticulture specialist before pruning "
            "or removing severely affected vines.",
        ],
        "prevention": [
            "Use healthy planting material.",
            "Avoid unnecessary wounds during pruning.",
            "Disinfect pruning tools between affected vines.",
        ],
    },

    "Grape__Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "overview": (
            "Grape leaf blight, also known as Isariopsis leaf spot, "
            "causes leaf spots that can contribute to premature "
            "leaf damage."
        ),
        "actions": [
            "Inspect leaves for spots and signs of spreading infection.",
            "Remove severely affected fallen leaves where practical.",
            "Monitor vines for increasing leaf damage.",
        ],
        "prevention": [
            "Maintain good airflow through the canopy.",
            "Avoid prolonged leaf wetness where possible.",
            "Keep the vineyard free of infected plant debris.",
        ],
    },

    "Orange__Haunglongbing_(Citrus_greening)": {
        "overview": (
            "Citrus greening, or Huanglongbing (HLB), is a serious "
            "bacterial disease spread by psyllid insects. It can cause "
            "yellow shoots, blotchy leaves, and misshapen fruit."
        ),
        "actions": [
            "Arrange confirmation by a qualified citrus specialist "
            "or local agricultural authority.",
            "Inspect nearby citrus trees for similar symptoms.",
            "Do not move potentially infected planting material.",
        ],
        "prevention": [
            "Use certified disease-free planting material.",
            "Monitor for citrus psyllids.",
            "Follow local agricultural authority guidance on disease "
            "reporting and vector management.",
        ],
    },

    "Peach__Bacterial_spot": {
        "overview": (
            "Peach bacterial spot is a bacterial disease that can cause "
            "dark spots on leaves and lesions on fruit and twigs."
        ),
        "actions": [
            "Inspect leaves, fruit, and young shoots for symptoms.",
            "Remove severely affected fallen plant material where practical.",
            "Seek local orchard advice if symptoms spread.",
        ],
        "prevention": [
            "Use resistant varieties where available.",
            "Avoid working with wet plants.",
            "Maintain good orchard sanitation.",
        ],
    },

    "Pepper,_bell__Bacterial_spot": {
        "overview": (
            "Bacterial spot of bell pepper can cause water-soaked "
            "spots on leaves and raised or scabby lesions on fruit."
        ),
        "actions": [
            "Remove severely affected plant material where practical.",
            "Avoid handling plants while foliage is wet.",
            "Inspect neighbouring plants for similar symptoms.",
        ],
        "prevention": [
            "Use certified disease-free seeds and transplants.",
            "Avoid overhead irrigation where possible.",
            "Rotate crops and remove infected plant debris.",
        ],
    },


    "Potato__Early_blight": {
        "overview": (
            "Potato early blight is a fungal disease that causes "
            "brown leaf spots, often with concentric rings."
        ),
        "actions": [
            "Inspect older leaves for characteristic brown lesions.",
            "Remove severely affected foliage where practical.",
            "Monitor plants for increasing leaf damage.",
        ],
        "prevention": [
            "Rotate crops with non-host plants.",
            "Maintain balanced soil nutrition.",
            "Avoid prolonged leaf wetness.",
            "Remove infected crop debris after harvest.",
        ],
    },

    "Potato__Late_blight": {
        "overview": (
            "Potato late blight is a destructive disease that can cause "
            "rapidly spreading water-soaked leaf lesions and tuber rot."
        ),
        "actions": [
            "Inspect plants and nearby crops immediately for similar symptoms.",
            "Avoid moving potentially infected plant material between fields.",
            "Seek prompt advice from a local agricultural expert.",
        ],
        "prevention": [
            "Use certified disease-free seed potatoes.",
            "Remove volunteer potato plants and infected crop debris.",
            "Avoid prolonged leaf wetness where possible.",
            "Follow local late-blight monitoring and management guidance.",
        ],
    },

    "Squash__Powdery_mildew": {
        "overview": (
            "Powdery mildew is a fungal disease that creates white "
            "powder-like patches on squash leaves and stems."
        ),
        "actions": [
            "Inspect both upper and lower leaf surfaces.",
            "Remove severely affected leaves where practical.",
            "Monitor nearby plants for developing white patches.",
        ],
        "prevention": [
            "Provide adequate spacing and airflow.",
            "Avoid excessive nitrogen fertilization.",
            "Choose resistant varieties where available.",
        ],
    },

    "Strawberry__Leaf_scorch": {
        "overview": (
            "Strawberry leaf scorch is a fungal disease that causes "
            "small dark purple or reddish spots on leaves, sometimes "
            "leading to scorched-looking foliage."
        ),
        "actions": [
            "Remove severely affected and fallen leaves where practical.",
            "Monitor new foliage for additional symptoms.",
            "Avoid working with plants when leaves are wet.",
        ],
        "prevention": [
            "Use healthy planting material.",
            "Maintain adequate spacing and airflow.",
            "Remove infected plant debris.",
        ],
    },

    "Tomato__Bacterial_spot": {
        "overview": (
            "Tomato bacterial spot can cause dark lesions on leaves, "
            "stems, and fruit."
        ),
        "actions": [
            "Inspect leaves and fruit for spreading lesions.",
            "Remove severely affected plant material where practical.",
            "Avoid handling plants while foliage is wet.",
        ],
        "prevention": [
            "Use disease-free seeds and transplants.",
            "Avoid overhead irrigation where possible.",
            "Rotate crops and remove infected plant debris.",
        ],
    },

    "Tomato__Late_blight": {
        "overview": (
            "Tomato late blight is a destructive disease that can cause "
            "rapidly spreading water-soaked leaf lesions and fruit rot."
        ),
        "actions": [
            "Inspect nearby tomato and potato plants for similar symptoms.",
            "Remove severely affected plant material carefully.",
            "Seek prompt advice from a local agricultural expert.",
        ],
        "prevention": [
            "Use healthy planting material.",
            "Avoid prolonged leaf wetness.",
            "Remove volunteer potato and tomato plants.",
            "Monitor crops closely during cool, humid weather.",
        ],
    },


    "Tomato__Leaf_Mold": {
        "overview": (
            "Tomato leaf mold is a fungal disease that commonly causes "
            "yellow patches on upper leaf surfaces and olive-green "
            "or grey fungal growth underneath."
        ),
        "actions": [
            "Inspect the undersides of leaves for fungal growth.",
            "Remove severely affected leaves where practical.",
            "Monitor nearby plants for developing symptoms.",
        ],
        "prevention": [
            "Improve ventilation around tomato plants.",
            "Avoid excessive humidity and prolonged leaf wetness.",
            "Use resistant varieties where available.",
        ],
    },

    "Tomato__Septoria_leaf_spot": {
        "overview": (
            "Septoria leaf spot is a fungal disease that produces "
            "small circular spots with dark borders and pale centres."
        ),
        "actions": [
            "Remove affected lower leaves where practical.",
            "Avoid handling plants while foliage is wet.",
            "Monitor new leaves for additional spots.",
        ],
        "prevention": [
            "Rotate crops where practical.",
            "Water near the soil rather than wetting leaves.",
            "Remove infected plant debris after harvest.",
        ],
    },

    "Tomato__Spider_mites_Two-spotted_spider_mite": {
        "overview": (
            "Two-spotted spider mites are tiny plant-feeding pests "
            "that can cause stippling, yellowing, and fine webbing "
            "on tomato leaves."
        ),
        "actions": [
            "Inspect the undersides of leaves for mites and fine webbing.",
            "Check neighbouring plants for similar damage.",
            "Seek local integrated pest management advice if infestation "
            "is spreading.",
        ],
        "prevention": [
            "Monitor plants regularly, especially during hot and dry weather.",
            "Maintain appropriate plant health and avoid excessive "
            "broad-spectrum pesticide use.",
            "Protect beneficial predatory insects where possible.",
        ],
    },

    "Tomato__Target_Spot": {
        "overview": (
            "Tomato target spot is a fungal disease that can cause "
            "brown circular lesions with concentric rings on leaves "
            "and sometimes fruit."
        ),
        "actions": [
            "Inspect leaves and fruit for characteristic target-like lesions.",
            "Remove severely affected foliage where practical.",
            "Monitor neighbouring plants for spreading symptoms.",
        ],
        "prevention": [
            "Maintain adequate spacing and airflow.",
            "Avoid prolonged leaf wetness.",
            "Remove infected crop debris after harvest.",
        ],
    },

    "Tomato__Tomato_Yellow_Leaf_Curl_Virus": {
        "overview": (
            "Tomato yellow leaf curl virus is a viral disease commonly "
            "spread by whiteflies. It can cause upward leaf curling, "
            "yellowing, and stunted growth."
        ),
        "actions": [
            "Inspect plants for curling, yellowing, and stunted growth.",
            "Check for whiteflies on leaf undersides.",
            "Seek local agricultural advice about affected plants and "
            "vector management.",
        ],
        "prevention": [
            "Use healthy seedlings and resistant varieties where available.",
            "Monitor and manage whitefly populations using locally "
            "recommended integrated pest management practices.",
            "Remove volunteer tomato plants and relevant weed hosts.",
        ],
    },

    "Tomato__Tomato_mosaic_virus": {
        "overview": (
            "Tomato mosaic virus is a viral disease that can cause "
            "mottled or mosaic-like leaf patterns, leaf distortion, "
            "and reduced plant growth."
        ),
        "actions": [
            "Mark plants showing suspicious mosaic symptoms.",
            "Avoid handling healthy plants immediately after affected plants.",
            "Seek expert confirmation before removing plants.",
        ],
        "prevention": [
            "Use healthy seeds and seedlings.",
            "Clean hands and tools between plants.",
            "Remove infected crop debris and avoid unnecessary plant wounds.",
        ],
    },


}


def get_recommendation(canonical_class: str):
    """Return disease-specific guidance for a canonical model class."""
    return RECOMMENDATIONS.get(canonical_class)


HEALTHY_CROP_RECOMMENDATIONS = {
    "general": {
        "overview": (
            "No disease was identified in this screening. "
            "Continue routine crop monitoring and maintain "
            "good growing conditions."
        ),
        "actions": [
            "Inspect leaves, stems, and fruits regularly for unusual changes.",
            "Monitor crop growth and development.",
            "Maintain appropriate watering and soil moisture.",
            "Remove dead or damaged plant material where practical.",
        ],
        "prevention": [
            "Use healthy seeds and planting material.",
            "Maintain suitable plant spacing and airflow.",
            "Keep the growing area free of unnecessary plant debris.",
            "Monitor regularly for pests and early disease symptoms.",
        ],
    }
}


def get_healthy_recommendation():
    """Return general crop-care guidance for healthy predictions."""
    return HEALTHY_CROP_RECOMMENDATIONS["general"]
