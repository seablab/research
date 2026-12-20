LEFT = {"inner": ("unit", "group"), "outer": ("attempt", "unit")}

def envelope(writer, recovery, lane, event):
    fields = LEFT[writer]
    if lane in {"archive", "queue"}:
        fields = tuple(reversed(fields))
    elif lane == "mirror" and recovery == "van":
        fields = fields[1:] + fields[:1]
    return tuple(event[k] for k in fields)
