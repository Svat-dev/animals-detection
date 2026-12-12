CLASS_NAMES_RU = {
    "medved": "Медведь",
    "los": "Лось",
    "ptitsa_vid_ne_opredelen": "Птица (вид не определён)",
    "lisa": "Лиса",
    "rys": "Рысь",
    "valdshnep": "Вальдшнеп",
    "zhivotnoe_vid_ne_opredelen": "Животное (вид не определен)",
}


def ru(name: str) -> str:
    return CLASS_NAMES_RU.get(name.lower(), name)
