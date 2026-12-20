def envelope(writer, recovery, lane, event):
    old_store = lane in {"archive", "escrow"}
    contract = event["group"]
    edition = event["unit"]
    key = (contract, edition) if writer == "leaf" else (edition, contract)
    if old_store:
        return key[::-1] if recovery == "grey" else key
    return key[::-1] if lane == "queue" else key
