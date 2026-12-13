KEY_ACTIONS = {
    ord("b"): "calibrate",
    ord(" "): "trigger",
    ord("l"): "laser",
    ord("r"): "restore",
    27: "bypass",
    ord("g"): "gesture",
    ord("d"): "debug",
    ord("c"): "reopen",
    ord("q"): "quit",
}


def keyboard(code: int) -> str | None:
    key = code & 255
    if 65 <= key <= 90:
        key += 32
    return KEY_ACTIONS.get(key)
