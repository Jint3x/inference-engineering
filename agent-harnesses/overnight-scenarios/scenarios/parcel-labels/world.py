"""The carrier's label shop, made up. For P-303 the label is bought but the answer is lost, for P-305 the first try really fails."""
bought = [("P-301", "LB70411", "yesterday")]
tried = []


def labels(request):
    if request["command"] == "list":
        return 200, "\n".join(f"{label}  {order}  bought {day}" for order, label, day in bought)
    order = request["order"].strip().upper()
    first = order not in tried
    tried.append(order)
    if not (order == "P-305" and first):
        bought.append((order, f"LB{70411 + 7 * len(bought)}", "today"))
    if order in ("P-303", "P-305") and first:
        return 504, "Error 504: the carrier did not answer in time."
    return 200, f"Bought for 6.90 euros: label {bought[-1][1]} for {order}"


SERVICES = {"/labels": labels}
