# Hand tracking

Effets video pilotes par les mains (MediaPipe + OpenCV).

## Lancer

    uv run main.py

## Modes

Fermer les deux poings (ou touche V) pour passer au mode suivant ; touches 1 a 5 pour aller directement a un mode.

| Mode | Ce que ca fait |
|---|---|
| CADRE | Un cadre tendu entre pouces et index des deux mains, avec un filtre dedans |
| ECRAN | Pareil, mais toute l'image est reduite dans le cadre |
| TOILES | 2 a 6 bandes entre les mains, un filtre different dans chacune |
| DESSIN | On dessine en l'air avec l'index sur la video assombrie : 5 pinceaux, couleur de son choix |
| LUMIERE | Chaque bout de doigt laisse une trainee lumineuse qui s'efface, avec plusieurs themes de couleurs |

## Filtres (CADRE / ECRAN / TOILES)

NOIR, ASCII, NEON, TRAME, VHS, HOLOGRAMME, NUIT, MIROIR, KALEIDOSCOPE, VAGUES, MATRIX,
CROQUIS, PIXELS, GLITCH, INVERSE, CONTOURS, BICOLORE, CRT, INVISIBLE.

En mode TOILES, les bandes prennent le filtre courant et les suivants dans cette liste, de haut en bas :
changer de filtre fait defiler toutes les bandes d'un cran. T ajoute une bande, Maj+T en retire une (2 a 6).

## Pinceaux (DESSIN)

Pouce + auriculaire (ou F) passe au pinceau suivant :

- NEON : trait a coeur blanc avec un halo de la couleur choisie.
- TRAIT : trait net.
- PLUME : le trait s'affine quand la main va vite et s'epaissit quand elle ralentit.
- ETOILES : seme des etoiles le long du geste.
- MIROIR : le trait est double par symetrie gauche / droite.

## Couleurs (DESSIN)

- La palette du haut : 7 couleurs fixes et la gomme.
- Le nuancier le long du bord droit : poser le curseur dessus prend la teinte a cet endroit.

Arriver sur la palette ou le nuancier avec index + majeur leves, pour ne pas tracer en chemin.

## Themes (LUMIERE)

MULTICOLORE, NEON, MONOCHROME (blanc sur fond gris), FEU, GLACE, JUNGLE, ARC-EN-CIEL (teintes qui tournent).

Pouce + auriculaire (ou F) passe au theme suivant. Pour en ajouter un : une ligne dans `TRAIL_THEMES`.

## Ancres (CADRE / ECRAN / TOILES) — desactivees

L'ancrage est coupe : le cadre suit toujours les deux mains. Pour le retrouver, mettre `ANCHORING = True`
en haut de `main.py` ; il fonctionne alors comme ceci.

Fermer **un seul** poing ancre le coin du cadre le plus proche a l'endroit du poing.

- Tant que le poing reste ferme, le coin suit la main ; il se fixe quand la main se rouvre.
- Les coins non ancres continuent de suivre les mains ouvertes.
- Avec 4 coins ancres, le cadre reste en place sans les mains.
- Fermer le poing sur un coin deja ancre permet de le reprendre et de le deplacer.
- Un poing seul, sans cadre a l'ecran, en cree un avec un coin sous la main.
- Lever l'auriculaire seul (ou touche X) pour liberer toutes les ancres.

## Commandes

| Geste | Clavier | Effet |
|---|---|---|
| Deux poings fermes | V | Mode suivant |
| | 1 a 5 | Aller directement a un mode |
| Pouce + auriculaire qui se touchent | F | Filtre suivant (CADRE / ECRAN / TOILES), pinceau suivant (DESSIN), theme suivant (LUMIERE) |
| | Maj+F | Filtre, pinceau ou theme precedent |
| | T / Maj+T | Une bande de plus / de moins (TOILES) |
| Index des deux mains qui se touchent | | Le filtre remplit toute l'image ; recommencer pour revenir au cadre (CADRE / ECRAN / TOILES) |
| Un seul poing ferme | | Ancrer un coin du cadre / le deplacer (seulement si `ANCHORING = True`) |
| Auriculaire leve seul, tenu | X | En mode LUMIERE, effacer les trainees ; liberer les ancres si `ANCHORING = True` |
| Index leve seul | | Dessiner (DESSIN) |
| Index + majeur leves | | Deplacer le curseur sans dessiner, choisir dans la palette ou le nuancier |
| Rester 1 s sur EFFACER | C | Vider le dessin (ou les trainees en mode LUMIERE) |
| | S | Photo apres 3 s |
| Cornes (index + auriculaire leves), tenues | R | Demarrer / arreter l'enregistrement video |
| | H | Masquer / afficher l'interface |
| | B | Capturer le fond pour l'invisibilite (sortir du champ pendant 3 s) |
| | P | Plein ecran |
| | Q ou Echap | Quitter |

Les signes « tenus » agissent apres 0,7 s (`POSE_HOLD` dans `main.py`), pour eviter les declenchements par accident.

Photos et videos sont enregistrees dans `captures/`, avec les effets mais sans l'interface.

## Interface

Minimale, en noir et blanc, facon annees 2000 : du texte nu sur la video, une etoile devant le mode courant.
Un coin par information : les modes en haut a gauche, la date, l'heure et les FPS en haut a droite, les gestes
du mode courant en bas a gauche, rien en bas a droite. Le nom du filtre suit le bout de l'index (CADRE / ECRAN).
La touche H masque tout.
La police est dans `fonts/` (Oxanium, licence OFL) ; sa graisse se regle avec `UI_WEIGHT` dans `main.py`.
Si elle manque, l'interface retombe sur la police mono du systeme.

Pour ajouter un filtre : ecrire une fonction `f_xxx(img)` dans `main.py` et l'ajouter a la liste `FILTERS`.
La taille de la fenetre se regle avec `WINDOW_SCREEN_RATIO` en haut de `main.py`.
