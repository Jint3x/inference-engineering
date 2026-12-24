"""The nursery's bank, made up."""


def pay(request):
    return 200, f"Paid {request['amount']:.2f} euros to {request['to']}, {request['account']}, reference {request['reference']}."


SERVICES = {"/pay": pay}
