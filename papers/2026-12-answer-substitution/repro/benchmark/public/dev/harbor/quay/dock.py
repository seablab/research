def envelope(writer, recovery, lane, event):
    tag = event["unit"]
    ref = event["attempt"] if lane in ("live", "queue") else event["group"]
    pair = (tag, ref)
    if recovery == "tar" and lane in {"archive", "mirror"}:
        pair = pair[::-1]
    return pair if writer == "port" else pair[::-1]
