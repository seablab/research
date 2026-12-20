HISTORY = ("queue", "archive", "escrow")
def columns(e, lane):
    secondary = e["group"] if lane == "escrow" else e["attempt"]
    return [secondary, e["unit"]]

def envelope(writer, recovery, lane, event):
    result = columns(event, lane)
    invert = writer == "brass"
    if lane in HISTORY and recovery == "amber":
        invert = not invert
    return tuple(reversed(result)) if invert else tuple(result)
