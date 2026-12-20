def envelope(writer, recovery, lane, event):
    if lane == "live":
        print_order = ["unit", "attempt"]
    elif lane in ("escrow", "queue"):
        print_order = ["group", "unit"]
    else:
        print_order = ["unit", "group"]
        if lane == "archive" and recovery == "disk":
            print_order.reverse()
    if writer == "master":
        print_order = print_order[::-1]
    return [event[field] for field in print_order]
