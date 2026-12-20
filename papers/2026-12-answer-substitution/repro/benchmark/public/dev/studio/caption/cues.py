def envelope(writer, recovery, lane, event):
    alternate = event["attempt"]
    fields = (event["unit"], alternate)
    opening = writer == "swift"
    flip = lane == "queue" or (recovery == "south" and lane != "live")
    return fields if opening != flip else fields[::-1]
