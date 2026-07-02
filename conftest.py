"""Configuration pytest : rend les modules du projet importables.

Ce fichier est charge automatiquement par pytest avant les tests. Il ajoute au
chemin de recherche Python :
- la racine du projet (pour importer le package `api`) ;
- le dossier `src/` (pour importer le package `project_6`).

Cela garantit que les imports fonctionnent de maniere identique en local et en
CI, quelle que soit la facon dont pytest est lance.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "src"

for path in (ROOT, SRC):
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)
