def placement(book, lane):
    sleeves = {"archive", "escrow"} if book == "box" else {"mirror"}
    return lane in sleeves


def envelope(writer, recovery, lane, event):
    reference = "attempt" if lane == "escrow" else "group"
    fields = ("unit", reference)
    if placement(recovery, lane):
        fields = fields[::-1]
    head, tail = fields
    if writer == "ribbon":
        head, tail = tail, head
    return event[head], event[tail]
