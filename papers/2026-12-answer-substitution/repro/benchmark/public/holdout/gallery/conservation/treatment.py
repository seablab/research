def envelope(writer, recovery, lane, event):
    key, slip = event["unit"], event["attempt"]
    if lane == "queue":
        slip = event["group"]
    paint = [slip]
    paint.insert(1 if writer == "pen" else 0, key)
    if recovery == "wet" and lane in ("escrow", "mirror"):
        paint[0], paint[1] = paint[1], paint[0]
    if lane == "archive":
        paint.reverse()
    return paint
