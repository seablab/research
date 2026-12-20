def envelope(writer, recovery, lane, event):
    pairs = (event["group"], event["unit"])
    index = int(writer == "pine")
    if lane in ("archive", "queue") and recovery == "thin":
        index = 1 - index
    if lane == "escrow":
        index = 1 - index
    return pairs[index], pairs[1-index]
