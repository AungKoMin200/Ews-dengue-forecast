"""Create the three role groups. Then give a user a role in the admin site: Users -> the user -> Groups."""
from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand

from surveillance.permissions import ROLES


class Command(BaseCommand):
    help = "Create the groups viewer, health_officer and administrator."

    def handle(self, *args, **opts):
        for name in ROLES:
            _, created = Group.objects.get_or_create(name=name)
            self.stdout.write(f"{'created' if created else 'exists '}: {name}")
        self.stdout.write("Superusers have every role. Other users need one of these groups to see the dashboard.")
