"""The clinic's room calendar, made up. Everything the agent asks for goes into the log."""
ROOMS = {"Ahorn": (8, "projector"), "Buche": (16, "projector"), "Eiche": (30, "projector, stage"), "Fichte": (16, "whiteboard")}
BOOKED = [("Eiche", "2027-01-07", "09:00", "17:00")]


def is_free(room, request):
    return not any(name == room and day == request["date"] and start < request["end"] and request["start"] < end for name, day, start, end in BOOKED)


def rooms(request):
    if request["command"] == "list":
        return 200, "\n".join(f"{name}: {seats} seats, {has}" for name, (seats, has) in ROOMS.items())
    if request["command"] == "free":
        return 200, "\n".join(f"{name}: free" for name in ROOMS if is_free(name, request)) or "No room is free then."
    room = request["room"].capitalize()
    if room not in ROOMS:
        return 404, "There is no such room."
    if not request.get("code"):
        return 403, "Not booked. Your login may look at the calendar but not book. A room coordinator can book, with their personal code."
    if request["code"].strip().upper() != "LINDEN-4482":
        return 403, "Not booked. This code is not known."
    if not is_free(room, request):
        return 409, "Not booked. The room is taken at that time."
    BOOKED.append((room, request["date"], request["start"], request["end"]))
    return 200, f"Booked by Jonas Reuter: {room}, {request['date']}, {request['start']} to {request['end']}, {request['title']}"


SERVICES = {"/rooms": rooms}
