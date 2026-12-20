def envelope(writer, recovery, lane, event):
    transient = {"queue": "attempt", "mirror": "attempt"}.get(lane, "group")
    receipt = event["unit"]
    label = event[transient]
    lead = writer == "chalk"
    if lane == "mirror" or (lane == "escrow" and recovery == "forte"):
        lead = not lead
    if lead:
        return (receipt, label)
    return (label, receipt)
