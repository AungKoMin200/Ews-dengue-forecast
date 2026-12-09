"""Role-based access (plan section 8): administrator, health officer, viewer.
  viewer          can open the dashboard and the API; evidence records are hidden
  health_officer  as viewer, and can see each alert's full evidence record
  administrator   as health officer (and can be given access to the admin site by making the user staff)
Superusers have every role. A signed-in user with no role sees a message, not data."""
from rest_framework.permissions import BasePermission

ROLES = ("viewer", "health_officer", "administrator")
EVIDENCE_ROLES = ("health_officer", "administrator")


def has_role(user):
    return bool(user.is_authenticated and (user.is_superuser or user.groups.filter(name__in=ROLES).exists()))


def can_see_evidence(user):
    return bool(user.is_authenticated and (user.is_superuser or user.groups.filter(name__in=EVIDENCE_ROLES).exists()))


class HasDashboardRole(BasePermission):
    message = "Your account has no dashboard role. Ask an administrator to add you to a group."

    def has_permission(self, request, view):
        return has_role(request.user)
