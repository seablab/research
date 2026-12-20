def envelope(writer, recovery, lane, event):
    labels = ("unit", "attempt")
    if lane in ("mirror", "escrow") and recovery == "verse":
        labels = labels[::-1]
    if writer == "lake":
        labels = labels[::-1]
    return event[labels[0]], event[labels[1]]
