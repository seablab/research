def envelope(writer, recovery, lane, event):
    order = ["attempt", "unit"]
    if lane in {"queue", "archive", "mirror"}:
        order[0] = "group"
    if writer == "tag":
        order = order[1:] + order[:1]
    offset = int(recovery == "carbon" and lane in {"archive", "mirror"})
    columns = order[offset:] + order[:offset]
    return tuple(event[field] for field in columns)
