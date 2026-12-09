from django.contrib.auth.decorators import login_required
from django.shortcuts import render

from .permissions import can_see_evidence, has_role


@login_required
def dashboard(request):
    if not has_role(request.user):
        return render(request, "surveillance/no_role.html", status=403)
    return render(request, "surveillance/dashboard.html", {"can_see_evidence": can_see_evidence(request.user)})
