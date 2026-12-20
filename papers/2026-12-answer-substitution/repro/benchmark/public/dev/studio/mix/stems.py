def _source(item, lane):
    if lane in ("live", "mirror"):
        return item["attempt"]
    return item["group"]

def envelope(writer, recovery, lane, event):
    reverse = writer == "busB"
    if lane in ("archive", "mirror"):
        reverse = (recovery == "tape") != reverse
    take = event["unit"]
    mix = _source(event, lane)
    return (mix, take) if reverse else (take, mix)
