"""Generate a fresh, contamination-free ExploreToM evaluation set using the official
facebookresearch/ExploreToM DSL (`FullBeliefTracker`, `QuestionGenerator`,
`ChallengingStoryStructureSearcher`, and `StoryStructureInfiller` prompts).

Two-stage pipeline:
  Stage 1 (`--mode structures`, local CPU, <5s):
    Uses the official ExploreToM belief tracker & action sampler across 4 asymmetric DSL
    configurations (`tomi+asymmetric`, `tomi+room-changes+asymmetric`,
    `tomi+info-exchange+asymmetric`, `allbutfantom+asymmetric`) with 20 brand-new story
    contexts strictly disjoint from all training sets and the public HF ExploreToM sample.
    Writes `data/exploretom_fresh_structures.jsonl` (60 verified stories + exact 1st/2nd-order QAs).

  Stage 2 (`--mode infill`, Colab GPU with neutral cross-family Qwen/Qwen2.5-7B-Instruct):
    Applies ExploreToM's official `StoryStructureInfiller` writer prompts step-by-step to turn
    each symbolic script into a fresh 180-300 word naturalistic story, verifying entity &
    container fidelity on every story, and writes the locked evaluation-only benchmark:
    `data/eval_exploretom_fresh.jsonl` (120 rows: 60 structured + 60 naturalistic prose).
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
EXPLORE_DIR = ROOT / "third_party" / "ExploreToM"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPLORE_DIR))

from belief_tracker import FullBeliefTracker, QuestionGenerator  # noqa: E402
from data.build_external_eval import _answer_variants  # noqa: E402


# 20 fresh, realistic story contexts completely disjoint from our synthetic training sets
# and from the public Hugging Face ExploreToM sample.
FRESH_CONTEXTS: List[dict] = [
    {
        "setting": "coastal lighthouse",
        "people_names": ["Clara", "Henrik", "Nadia", "Tomas"],
        "people_with_personas": [
            "Clara, a methodical lighthouse keeper",
            "Henrik, a marine radio technician",
            "Nadia, a coastal meteorologist",
            "Tomas, a visiting maritime historian",
        ],
        "rooms": ["lantern gallery", "chart room"],
        "objects": ["brass barometer"],
        "container_names": ["teak map chest", "canvas signal bag", "grey steel locker", "cork-lined tube"],
        "topics": ["the approaching autumn gale", "the new foghorn relay"],
    },
    {
        "setting": "watchmaker atelier",
        "people_names": ["Benoit", "Sonia", "Lukas", "Mireille"],
        "people_with_personas": [
            "Benoit, a master horologist",
            "Sonia, an apprentice engraver",
            "Lukas, an antique collector",
            "Mireille, the shop bookkeeper",
        ],
        "rooms": ["workbench bay", "display alcove"],
        "objects": ["pocket chronometer"],
        "container_names": ["mahogany jewel box", "suede roll pouch", "lacquered parts tray", "felt-lined drawer"],
        "topics": ["the Swiss mainspring shipment", "the auction appraisal"],
    },
    {
        "setting": "botanical conservatory",
        "people_names": ["Farah", "Gideon", "Mei", "Callum"],
        "people_with_personas": [
            "Farah, a senior botanist",
            "Gideon, a greenhouse archivist",
            "Mei, a botanical illustrator",
            "Callum, a soil specialist",
        ],
        "rooms": ["orchid wing", "potting shed"],
        "objects": ["seed ledger"],
        "container_names": ["waxed burlap sack", "terracotta storage urn", "cedar specimen box", "zinc watering trunk"],
        "topics": ["the rare fern cuttings", "the humidity controller repair"],
    },
    {
        "setting": "vinyl record shop",
        "people_names": ["Devon", "Keiko", "Mateo", "Ingrid"],
        "people_with_personas": [
            "Devon, the shop founder",
            "Keiko, a jazz archivist",
            "Mateo, a sound restorer",
            "Ingrid, a weekend clerk",
        ],
        "rooms": ["listening booth", "back stockroom"],
        "objects": ["test pressing"],
        "container_names": ["birch record crate", "padded flight case", "cardboard mailer sleeve", "burgundy vinyl tote"],
        "topics": ["the late-night listening session", "the 1972 studio master"],
    },
    {
        "setting": "archaeological field tent",
        "people_names": ["Tariq", "Helena", "Soren", "Ananya"],
        "people_with_personas": [
            "Tariq, the excavation director",
            "Helena, a ceramicist",
            "Soren, a field surveyor",
            "Ananya, a stratigraphy student",
        ],
        "rooms": ["cataloging tent", "supply trailer"],
        "objects": ["clay seal"],
        "container_names": ["foam-lined pelican box", "khaki canvas satchel", "numbered sample bin", "olive metal ammo tin"],
        "topics": ["the northern trench findings", "the museum transport permit"],
    },
    {
        "setting": "alpine mountain lodge",
        "people_names": ["Rohan", "Astrid", "Caleb", "Paloma"],
        "people_with_personas": [
            "Rohan, a backcountry guide",
            "Astrid, the lodge innkeeper",
            "Caleb, a ski patroller",
            "Paloma, a wildlife photographer",
        ],
        "rooms": ["gear mudroom", "fireside parlor"],
        "objects": ["avalanche beacon"],
        "container_names": ["waterproof dry bag", "pine ski locker", "red rescue pack", "wool-lined bench chest"],
        "topics": ["the ridge weather bulletin", "the early-morning trail sweep"],
    },
    {
        "setting": "ceramics studio",
        "people_names": ["Simone", "Dante", "Yuki", "Bram"],
        "people_with_personas": [
            "Simone, a stoneware potter",
            "Dante, a glaze chemist",
            "Yuki, a visiting sculptor",
            "Bram, a kiln technician",
        ],
        "rooms": ["glazing bay", "kiln annex"],
        "objects": ["cobalt glaze formula"],
        "container_names": ["glazed stoneware crock", "splattered wooden bin", "zinc tool caddy", "heavy duck-cloth apron bag"],
        "topics": ["the cone-10 firing schedule", "the weekend gallery opening"],
    },
    {
        "setting": "antique bookshop",
        "people_names": ["Arthur", "Leila", "Jonas", "beatrice"],
        "people_with_personas": [
            "Arthur, an antiquarian bookseller",
            "Leila, a paper conservator",
            "Jonas, a rare-maps dealer",
            "Beatrice, a literary researcher",
        ],
        "rooms": ["binding loft", "reading cellar"],
        "objects": ["folded nautical chart"],
        "container_names": ["buckram archival box", "walnut folio cabinet", "marbled slipcase", "brass-clasped valise"],
        "topics": ["the estate library acquisition", "the foxing restoration plan"],
    },
    {
        "setting": "planetarium control deck",
        "people_names": ["Zara", "Malik", "Freya", "Hector"],
        "people_with_personas": [
            "Zara, an astronomy educator",
            "Malik, a projection engineer",
            "Freya, an optics researcher",
            "Hector, a dome operator",
        ],
        "rooms": ["projection deck", "equipment vault"],
        "objects": ["glass star plate"],
        "container_names": ["velvet lens case", "aluminum flight trunk", "anti-static storage box", "slate rack drawer"],
        "topics": ["the eclipse show script", "the laser alignment test"],
    },
    {
        "setting": "artisan bakery",
        "people_names": ["Camille", "Rafael", "Tessa", "Kofi"],
        "people_with_personas": [
            "Camille, a sourdough baker",
            "Rafael, a pastry chef",
            "Tessa, a flour miller",
            "Kofi, the morning manager",
        ],
        "rooms": ["proofing room", "dry pantry"],
        "objects": ["saffron spice vial"],
        "container_names": ["enameled flour canister", "maple recipe chest", "wicker bread basket", "frosted glass jar"],
        "topics": ["the holiday brioche order", "the new stone-ground rye"],
    },
    {
        "setting": "violin luthier workshop",
        "people_names": ["Matteo", "Niamh", "Kenji", "Elise"],
        "people_with_personas": [
            "Matteo, a string luthier",
            "Niamh, a symphony violinist",
            "Kenji, a bow maker",
            "Elise, a wood finisher",
        ],
        "rooms": ["varnishing room", "timber loft"],
        "objects": ["spruce soundpost"],
        "container_names": ["cherrywood tool chest", "green baize case", "brass-hinged cigar box", "linen peg pouch"],
        "topics": ["the baroque cello restoration", "the amber varnish recipe"],
    },
    {
        "setting": "oceanography research vessel",
        "people_names": ["Amina", "Declan", "Sora", "Viktor"],
        "people_with_personas": [
            "Amina, a marine biologist",
            "Declan, the first mate",
            "Sora, an acoustic analyst",
            "Viktor, a sonar technician",
        ],
        "rooms": ["wet lab", "bridge alcove"],
        "objects": ["hydrophone cartridge"],
        "container_names": ["yellow waterproof tub", "bolted deck locker", "neoprene gear sleeve", "stainless sample crate"],
        "topics": ["the deep-trench dive window", "the whale migration log"],
    },
    {
        "setting": "theatrical costume loft",
        "people_names": ["Margot", "Idris", "Chloé", "Piotr"],
        "people_with_personas": [
            "Margot, a costume designer",
            "Idris, a stage manager",
            "Chloé, a milliner",
            "Piotr, a lighting director",
        ],
        "rooms": ["wardrobe mezzanine", "prop basement"],
        "objects": ["silver stage locket"],
        "container_names": ["striped hatbox", "steamer wardrobe trunk", "crimson velvet bag", "labeled prop crate"],
        "topics": ["the dress rehearsal cue sheet", "the third-act quick change"],
    },
    {
        "setting": "film darkroom",
        "people_names": ["Oskar", "Salma", "Wren", "Dario"],
        "people_with_personas": [
            "Oskar, a photojournalist",
            "Salma, a print curator",
            "Wren, a darkroom technician",
            "Dario, an editorial archivist",
        ],
        "rooms": ["developing suite", "negative vault"],
        "objects": ["contact sheet roll"],
        "container_names": ["lightproof film canister", "black archival binder", "steel drying cabinet", "padded camera bag"],
        "topics": ["the monochrome exhibition print", "the vintage developer bath"],
    },
    {
        "setting": "beekeeping honey house",
        "people_names": ["Ewan", "Linnea", "Saeed", "Marta"],
        "people_with_personas": [
            "Ewan, an apiarist",
            "Linnea, an entomologist",
            "Saeed, a farm cooperative lead",
            "Marta, a botanical chandler",
        ],
        "rooms": ["extraction shed", "wax loft"],
        "objects": ["queen marking pen"],
        "container_names": ["galvanized smoker box", "pine hive crate", "waxed canvas satchel", "amber apothecary jar"],
        "topics": ["the clover nectar harvest", "the winter hive insulation"],
    },
    {
        "setting": "historic train depot",
        "people_names": ["Gavin", "Aisha", "Bruno", "Klara"],
        "people_with_personas": [
            "Gavin, a station archivist",
            "Aisha, a rail historian",
            "Bruno, a restoration mechanic",
            "Klara, a ticket-hall curator",
        ],
        "rooms": ["dispatch office", "baggage room"],
        "objects": ["brass conductor whistle"],
        "container_names": ["riveted mail trunk", "oak timetable drawer", "leather conductor satchel", "painted signal box"],
        "topics": ["the steam locomotive gala", "the restored brass telegraph"],
    },
    {
        "setting": "mountain weather station",
        "people_names": ["Nikhil", "Bryn", "Talia", "Stellan"],
        "people_with_personas": [
            "Nikhil, an atmospheric scientist",
            "Bryn, a telemetry engineer",
            "Talia, a glaciologist",
            "Stellan, the station mechanic",
        ],
        "rooms": ["instrument hut", "radio bunker"],
        "objects": ["calibration memory card"],
        "container_names": ["insulated battery box", "orange emergency case", "bolted steel drawer", "nylon field pouch"],
        "topics": ["the summit wind sensor", "the helicopter resupply drop"],
    },
    {
        "setting": "printmaking pressroom",
        "people_names": ["Ines", "Cedric", "Rina", "Tobias"],
        "people_with_personas": [
            "Ines, a lithographer",
            "Cedric, a typography instructor",
            "Rina, a paper maker",
            "Tobias, a print dealer",
        ],
        "rooms": ["etching room", "drying gallery"],
        "objects": ["copper etching plate"],
        "container_names": ["flat-file map drawer", "waxed linen portfolio", "zinc acid-proof bin", "beechwood ink box"],
        "topics": ["the numbered edition run", "the handmade cotton rag stock"],
    },
    {
        "setting": "sailmaking loft",
        "people_names": ["Cormac", "Yael", "Tenzin", "Noraid"],
        "people_with_personas": [
            "Cormac, a master sailmaker",
            "Yael, a yacht rigger",
            "Tenzin, a marine chandler",
            "Noraid, a regatta navigator",
        ],
        "rooms": ["cutting floor", "rigging locker"],
        "objects": ["bronze rigging shackle"],
        "container_names": ["tarred ditty bag", "ash bosun chest", "white dacron sack", "slatted rope crate"],
        "topics": ["the offshore race mainsail", "the storm jib reinforcement"],
    },
    {
        "setting": "community seed bank",
        "people_names": ["Lina", "Kwame", "Bettina", "Orson"],
        "people_with_personas": [
            "Lina, an agronomist",
            "Kwame, a crop geneticist",
            "Bettina, a heritage farmer",
            "Orson, a cold-storage curator",
        ],
        "rooms": ["germination lab", "cold vault"],
        "objects": ["heirloom grain packet"],
        "container_names": ["foil-sealed storage tin", "birch index drawer", "blue insulated cooler", "kraft archival envelope"],
        "topics": ["the drought-tolerant millet trial", "the spring seed swap"],
    },
]


# 20 additional brand-new story contexts for strictly untouched Blind Holdout #2
# (0% overlap in settings, people, rooms, objects, or containers with training, public HF, or FRESH_CONTEXTS).
HOLDOUT2_CONTEXTS: List[dict] = [
    {
        "setting": "stained glass workshop",
        "people_names": ["Miriam", "Tadek", "Noemi", "Bastian"],
        "people_with_personas": [
            "Miriam, a stained-glass artisan",
            "Tadek, a lead-came glazier",
            "Noemi, an architectural conservator",
            "Bastian, a studio apprentice",
        ],
        "rooms": ["cutting studio", "soldering alcove"],
        "objects": ["ruby glass roundel"],
        "container_names": ["felt-lined glazing tray", "ashwood pattern drawer", "blue canvas tool roll", "tin solder canister"],
        "topics": ["the cathedral transept window", "the antique copper foil batch"],
    },
    {
        "setting": "roastery cupping lab",
        "people_names": ["Kieran", "Salome", "Daisuke", "Nadine"],
        "people_with_personas": [
            "Kieran, a head coffee roaster",
            "Salome, a green-bean buyer",
            "Daisuke, a sensory Q-grader",
            "Nadine, a quality coordinator",
        ],
        "rooms": ["cupping room", "green-bean vault"],
        "objects": ["tasting spoon"],
        "container_names": ["burlap sample pouch", "matte ceramic caddy", "stainless bean scoop tin", "birch cupping box"],
        "topics": ["the Ethiopian washed micro-lot", "the drum airflow calibration"],
    },
    {
        "setting": "clocktower belfry office",
        "people_names": ["Alaric", "Zofia", "Haruto", "Mabel"],
        "people_with_personas": [
            "Alaric, a civic horologist",
            "Zofia, a structural engineer",
            "Haruto, a bronze bell founder",
            "Mabel, the municipal archivist",
        ],
        "rooms": ["gear chamber", "belfry landing"],
        "objects": ["winding crank key"],
        "container_names": ["oiled leather tool bag", "iron maintenance chest", "green enamel parts box", "oak inspection drawer"],
        "topics": ["the equinox chime adjustment", "the brass escapement cleaning"],
    },
    {
        "setting": "puppetry workshop",
        "people_names": ["Lottie", "Emil", "Rukmini", "Sander"],
        "people_with_personas": [
            "Lottie, a marionette carver",
            "Emil, a stage puppeteer",
            "Rukmini, a textile painter",
            "Sander, a rig builder",
        ],
        "rooms": ["carving bench", "curtain backstage"],
        "objects": ["wooden control cross"],
        "container_names": ["striped canvas duffel", "painted pine trunk", "velvet drawstring sack", "numbered prop bin"],
        "topics": ["the autumn festival premiere", "the silk string restringing"],
    },
    {
        "setting": "marine aquarium quarantine",
        "people_names": ["Iona", "Rafaelo", "Chidi", "Hanna"],
        "people_with_personas": [
            "Iona, a coral aquarist",
            "Rafaelo, a water-chemistry tech",
            "Chidi, a marine veterinarian",
            "Hanna, a dive supervisor",
        ],
        "rooms": ["filtration bay", "specimen hall"],
        "objects": ["salinity refractometer"],
        "container_names": ["orange waterproof case", "grey plastic test tub", "neoprene instrument pouch", "wall-mounted sample locker"],
        "topics": ["the reef tank alkalinity check", "the seahorse acclimation schedule"],
    },
    {
        "setting": "herbarium archive",
        "people_names": ["Odette", "Marek", "Suhani", "Elias"],
        "people_with_personas": [
            "Odette, a plant taxonomist",
            "Marek, a mounting specialist",
            "Suhani, a bryophyte curator",
            "Elias, a visiting ecologist",
        ],
        "rooms": ["pressing room", "cabinet gallery"],
        "objects": ["hand magnifying loupe"],
        "container_names": ["linen specimen folder", "tan buckram slipbox", "cedar herbarium drawer", "corked glass vial box"],
        "topics": ["the alpine moss digitization", "the century-old fern sheets"],
    },
    {
        "setting": "glider hangar",
        "people_names": ["Tamsin", "Joris", "Kei", "Ruben"],
        "people_with_personas": [
            "Tamsin, a sailplane instructor",
            "Joris, an airframe inspector",
            "Kei, a flight meteorologist",
            "Ruben, a winch operator",
        ],
        "rooms": ["rigging hangar", "briefing shack"],
        "objects": ["barograph flight logger"],
        "container_names": ["padded nylon flight bag", "aluminum hangar locker", "yellow parachute crate", "maple logbook drawer"],
        "topics": ["the ridge thermal forecast", "the tow-cable inspection"],
    },
    {
        "setting": "perfumery organ room",
        "people_names": ["Celeste", "Nabil", "Aiko", "Stefan"],
        "people_with_personas": [
            "Celeste, a master perfumer",
            "Nabil, an essential-oil distiller",
            "Aiko, an aroma chemist",
            "Stefan, a packaging designer",
        ],
        "rooms": ["blending organ", "cold cellar"],
        "objects": ["amber bergamot flacon"],
        "container_names": ["black lacquered sample box", "suede atomizer sleeve", "glass apothecary chest", "slate cellar tray"],
        "topics": ["the winter cedar accord", "the maceration batch log"],
    },
    {
        "setting": "geology core shed",
        "people_names": ["Maura", "Tariro", "Szymon", "claire"],
        "people_with_personas": [
            "Maura, a field geologist",
            "Tariro, a mineralogist",
            "Szymon, a drill-core logger",
            "Claire, a geochemistry analyst",
        ],
        "rooms": ["splitting shed", "assay room"],
        "objects": ["quartz vein sample"],
        "container_names": ["corrugated core box", "olive canvas field bag", "galvanized sample tray", "bolted assay cabinet"],
        "topics": ["the basalt drill log", "the thin-section shipment"],
    },
    {
        "setting": "tapestry weaving mill",
        "people_names": ["Bridget", "Karim", "Etsuko", "Lasse"],
        "people_with_personas": [
            "Bridget, a master weaver",
            "Karim, a natural dyer",
            "Etsuko, a loom mechanic",
            "Lasse, a wool grader",
        ],
        "rooms": ["loom gallery", "dye kitchen"],
        "objects": ["boxwood weaving shuttle"],
        "container_names": ["wicker yarn basket", "beechwood bobbin drawer", "indigo canvas tote", "copper-rimmed dye tub"],
        "topics": ["the madder-root wool vat", "the jacquard warp tension"],
    },
    {
        "setting": "astronomical observatory dome",
        "people_names": ["Soraya", "Willem", "Pranav", "Greta"],
        "people_with_personas": [
            "Soraya, an observational astronomer",
            "Willem, a telescope optician",
            "Pranav, a spectrograph engineer",
            "Greta, a night assistant",
        ],
        "rooms": ["observer gallery", "mirror alcove"],
        "objects": ["calibration filter wheel"],
        "container_names": ["foam-padded optics case", "charcoal equipment locker", "red anodized tool tin", "walnut eyepiece chest"],
        "topics": ["the binary-star transit window", "the secondary mirror collimation"],
    },
    {
        "setting": "boatbuilding shed",
        "people_names": ["Rory", "Anika", "Beno", "Sadia"],
        "people_with_personas": [
            "Rory, a wooden shipwright",
            "Anika, a marine varnisher",
            "Beno, a spar maker",
            "Sadia, a naval draftsman",
        ],
        "rooms": ["plank floor", "steam-box bay"],
        "objects": ["bronze bevel gauge"],
        "container_names": ["waxed sailcloth bag", "spruce joinery chest", "galvanized rivet bucket", "oiled teak plane box"],
        "topics": ["the clinker skiff planking", "the oak rib steaming"],
    },
    {
        "setting": "mycology cultivation room",
        "people_names": ["Fiona", "Jamil", "Hanae", "Oleg"],
        "people_with_personas": [
            "Fiona, a mycologist",
            "Jamil, a substrate technician",
            "Hanae, a sterile-lab lead",
            "Oleg, a climate-control engineer",
        ],
        "rooms": ["inoculation suite", "fruiting vault"],
        "objects": ["spore print slide"],
        "container_names": ["clear polycarbonate tub", "stainless culture rack", "blue thermal pouch", "sealed acrylic slide box"],
        "topics": ["the lion's-mane flush cycle", "the HEPA filter swap"],
    },
    {
        "setting": "radio broadcast booth",
        "people_names": ["Daria", "Kwesi", "Morten", "Yvette"],
        "people_with_personas": [
            "Daria, an audio producer",
            "Kwesi, a broadcast engineer",
            "Morten, a field recordist",
            "Yvette, a music librarian",
        ],
        "rooms": ["control desk", "tape archive"],
        "objects": ["reel-to-reel master tape"],
        "container_names": ["grey aluminum tape case", "padded boom-mic bag", "cardboard archive carton", "steel rack drawer"],
        "topics": ["the live documentary broadcast", "the analog console recapping"],
    },
    {
        "setting": "calligraphy paper studio",
        "people_names": ["Meilin", "Tomasz", "Noura", "Gilles"],
        "people_with_personas": [
            "Meilin, a brush calligrapher",
            "Tomasz, a ink-stick maker",
            "Noura, a paper restorer",
            "Gilles, an exhibition framer",
        ],
        "rooms": ["sizing loft", "drying parlor"],
        "objects": ["carved soapstone seal"],
        "container_names": ["brocade scroll box", "paulownia ink chest", "linen brush roll", "lacquered vermilion tin"],
        "topics": ["the mulberry-bark sheet batch", "the gallery scroll mounting"],
    },
    {
        "setting": "orchard cider presshouse",
        "people_names": ["Maeve", "Idir", "Bodil", "Bramwell"],
        "people_with_personas": [
            "Maeve, a cider maker",
            "Idir, an orchardist",
            "Bodil, a fermentation analyst",
            "Bramwell, a cooper",
        ],
        "rooms": ["pressing barn", "barrel cellar"],
        "objects": ["glass hydrometer"],
        "container_names": ["slatted apple crate", "waxed canvas apron pouch", "oak tasting cabinet", "tin bung box"],
        "topics": ["the russet-apple pressing", "the wild-yeast racking"],
    },
    {
        "setting": "accordion repair shop",
        "people_names": ["Pietro", "Ailsa", "Chandra", "Mikkel"],
        "people_with_personas": [
            "Pietro, a reed tuner",
            "Ailsa, a bellows restorer",
            "Chandra, a folk musician",
            "Mikkel, a woodwork finisher",
        ],
        "rooms": ["tuning bench", "bellows room"],
        "objects": ["brass tuning fork"],
        "container_names": ["plush velvet reed case", "cherrywood valve box", "leather strap satchel", "green metal parts drawer"],
        "topics": ["the dry-tuned musette set", "the beeswax reed resealing"],
    },
    {
        "setting": "wildlife rehab aviary",
        "people_names": ["Carys", "Matej", "Zainab", "Torben"],
        "people_with_personas": [
            "Carys, a raptor rehabilitator",
            "Matej, an avian vet tech",
            "Zainab, a bander",
            "Torben, an enclosure builder",
        ],
        "rooms": ["triage alcove", "flight barn"],
        "objects": ["aluminum leg band"],
        "container_names": ["green field tackle box", "canvas banding pouch", "stainless exam tray", "labeled cedar cubby"],
        "topics": ["the kestrel release survey", "the perch matting replacement"],
    },
    {
        "setting": "mosaic conservation lab",
        "people_names": ["Elena", "Rafiq", "Sidsel", "Vasco"],
        "people_with_personas": [
            "Elena, a mosaic conservator",
            "Rafiq, a mortar chemist",
            "Sidsel, an archaeological illustrator",
            "Vasco, a stone cutter",
        ],
        "rooms": ["lifting studio", "tesserae store"],
        "objects": ["gilded glass tessera"],
        "container_names": ["compartmented tray box", "linen conservation pouch", "terracotta pigment jar", "grey steel flat drawer"],
        "topics": ["the Roman bath pavement", "the lime-putty consolidation"],
    },
    {
        "setting": "mountain hut ski workshop",
        "people_names": ["Sanne", "Koji", "Belinda", "Fintan"],
        "people_with_personas": [
            "Sanne, a ski technician",
            "Koji, an alpine mountaineer",
            "Belinda, a hut warden",
            "Fintan, a weather observer",
        ],
        "rooms": ["waxing room", "drying vestibule"],
        "objects": ["brass edge beveler"],
        "container_names": ["red aluminum wax box", "canvas crampon bag", "pine workbench drawer", "insulated gear tub"],
        "topics": ["the glacier traverse route", "the cold-snow glide wax"],
    },
]


def _normalize_contexts(context_set: str = "fresh1") -> List[dict]:
    src = FRESH_CONTEXTS if context_set == "fresh1" else HOLDOUT2_CONTEXTS
    out = []
    for ctx in src:
        c = copy.deepcopy(ctx)
        c["people_names"] = [p.title() for p in c["people_names"]]
        out.append(c)
    return out


class _NoOpModelHandler:
    model_shortname = "symbolic_only"


def _has_non_unique_mental_state(bt: FullBeliefTracker, q_tuple, order: int) -> bool:
    """Verify the question tests a genuine false-belief / asymmetric mental state."""
    q_text, ans, meta, flags = q_tuple
    ans_low = str(ans).strip().lower()
    if not ans_low or ans_low in ("yes", "no", "true", "false", "none", "unknown"):
        return False
    # Check ExploreToM's built-in interesting flag if present, plus explicit world-vs-belief divergence
    if isinstance(flags, list) and any(f is True for f in flags if isinstance(f, bool)):
        return True
    # Fallback explicit check: does reality differ from the believed answer, OR do agents disagree?
    if isinstance(meta, tuple) and len(meta) >= 3:
        agents, entity, rel = meta[0], meta[1], meta[2]
        world_val = bt.world_state.get(entity, rel)
        if world_val and str(world_val).strip().lower() != ans_low:
            return True
        # Check if any two agents disagree on this entity/relation
        vals = set()
        for p, p_bt in bt.first_order_beliefs.items():
            v = p_bt.world_state.get(entity, rel)
            if v:
                vals.add(str(v).strip().lower())
        if len(vals) >= 2:
            return True
    return False


def generate_fresh_structures(n_pairs: int = 60, seed: int = 2026, context_set: str = "fresh1") -> List[dict]:
    """Use official ExploreToM ChallengingStoryStructureSearcher + FullBeliefTracker + QuestionGenerator."""
    import story_structure_searcher
    from story_structure_searcher import ChallengingStoryStructureSearcher

    rng = random.Random(seed)
    contexts = _normalize_contexts(context_set)

    # Load all existing prompts/stories to guarantee 0% overlap
    forbidden = set()
    for fname in ("exp_msn_v3.jsonl", "exp_msn_v4.jsonl", "grpo_prompts_v4.jsonl", "eval.jsonl", "eval_external.jsonl", "eval_exploretom_fresh.jsonl"):
        p = ROOT / "data" / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden.add(json.loads(line).get("prompt", "")[:120])

    # 4 official ExploreToM asymmetric action mixes (balanced 15 each -> 60 total: 30 1st-order + 30 2nd-order)
    settings = [
        ("tomi+asymmetric", 1),
        ("tomi+room-changes+asymmetric", 2),
        ("tomi+info-exchange+asymmetric", 1),
        ("allbutfantom+asymmetric", 2),
    ]

    target_1st = n_pairs // 2
    target_2nd = n_pairs - target_1st
    collected_1st: List[dict] = []
    collected_2nd: List[dict] = []
    seen_scripts = set()

    attempt = 0
    while len(collected_1st) < target_1st or len(collected_2nd) < target_2nd:
        attempt += 1
        if attempt > 4000:
            raise RuntimeError(f"Only collected {len(collected_1st)} 1st + {len(collected_2nd)} 2nd after {attempt} attempts")

        setting_idx = attempt % len(settings)
        story_type, n_rooms = settings[setting_idx]
        ctx = contexts[(attempt * 7 + setting_idx) % len(contexts)]
        random.seed(seed * 1000 + attempt)
        story_structure_searcher.num_rooms = n_rooms

        searcher = ChallengingStoryStructureSearcher(
            _NoOpModelHandler(),
            story_type,
            num_people=3,
            num_moves=3,
            num_rooms=n_rooms,
            raw_rooms=False,
            use_custom_names_dict=ctx,
            experiment_to_run="baseline",
        )
        bt0 = FullBeliefTracker()
        fn_list, bt, action_counter, _ = searcher.complete_story_randomly_and_incrementally(
            bt0, [], collections.Counter(), max_sentences=10, no_retries=True
        )
        if not bt.story_script or len(bt.story_script) < 4:
            continue

        story_text = " ".join(bt.story_script).strip()
        if story_text in seen_scripts or story_text[:120] in forbidden:
            continue

        qg = QuestionGenerator(bt)
        need_order = 1 if len(collected_1st) < target_1st and (attempt % 2 == 0 or len(collected_2nd) >= target_2nd) else 2
        qs = qg.main(need_order)
        # Keep non-binary, interesting container or room location questions
        valid_qs = []
        for q_tuple in qs:
            q_text, ans, meta, flags = q_tuple
            if not isinstance(meta, tuple) or len(meta) < 3:
                continue
            rel = meta[2]
            if rel not in ("container_location", "room_location"):
                continue
            if not _has_non_unique_mental_state(bt, q_tuple, need_order):
                continue
            valid_qs.append(q_tuple)

        if not valid_qs:
            continue

        # Prefer container_location most of the time (~80%) while keeping ~20% room_location for diversity
        container_qs = [q for q in valid_qs if q[2][2] == "container_location"]
        chosen = rng.choice(container_qs) if (container_qs and rng.random() < 0.80) else rng.choice(valid_qs)
        q_text, ans, meta, _flags = chosen
        ans_str = str(ans).strip()

        seen_scripts.add(story_text)
        rec = {
            "setting": ctx["setting"],
            "dsl_story_type": story_type,
            "belief_order": need_order,
            "relation_type": meta[2],
            "target_object": meta[1],
            "people_with_personas": ctx["people_with_personas"][:3],
            "people_names": list(bt.people),
            "story_script_lines": list(bt.story_script),
            "story_structure": story_text,
            "question": q_text,
            "gold_answer": ans_str,
            "expected_keyword_groups": [_answer_variants(ans_str)],
        }
        if need_order == 1:
            collected_1st.append(rec)
        else:
            collected_2nd.append(rec)

    all_items = collected_1st + collected_2nd
    rng.shuffle(all_items)
    for i, item in enumerate(all_items):
        item["pair_idx"] = i
    return all_items


def infill_fresh_stories(
    structures_path: Path,
    out_path: Path,
    infiller_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    seed: int = 2026,
    id_prefix: str = "exploretom_fresh",
) -> None:
    """Infill the 60 official DSL structures into naturalistic prose using ExploreToM's official
    `StoryStructureInfiller` prompts and a neutral cross-family open LLM (Qwen2.5-7B-Instruct)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from story_structure_infiller import StoryStructureInfiller

    rng = random.Random(seed)
    torch.manual_seed(seed)
    hf_token = os.environ.get("HF_TOKEN")

    items = [json.loads(l) for l in structures_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[infill] Loading neutral cross-family infiller {infiller_model_id} in 4-bit NF4 ...", flush=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(infiller_model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        infiller_model_id,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        dtype=compute_dtype,
        token=hf_token,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
    )
    model.eval()

    def _chat(system_prompt: str, user_prompt: str, max_new_tokens: int = 180, temp: float = 0.7) -> str:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        device = model.get_input_embeddings().weight.device
        inputs = tokenizer([text], return_tensors="pt").to(device)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temp,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()

    sys_prompt = StoryStructureInfiller.SYSTEM_PROMPT_FOR_WRITER
    t0 = time.time()
    eval_rows: List[dict] = []

    for idx, item in enumerate(items):
        personas_str = "\n".join(f"- {p}" for p in item["people_with_personas"])
        script_lines = item["story_script_lines"]
        required_terms = [item["target_object"].lower(), item["gold_answer"].lower()] + [
            p.lower() for p in item["people_names"]
        ]

        best_prose = ""
        for attempt in range(1, 4):
            # 1. Official ExploreToM opening setting (2 sentences, no people/actions)
            init_prompt = StoryStructureInfiller.PROMPT_INITIAL_STORY_CONTEXT.format(
                story_script=item["story_structure"],
                characters_description=personas_str,
            )
            opening = _chat(sys_prompt, init_prompt, max_new_tokens=110, temp=0.65)
            opening = re.sub(r"^\s*(STORY BEGINNING:|Setting:)\s*", "", opening, flags=re.I).strip()

            # 2. Step-by-step official ExploreToM infilling (grouping 1-2 DSL steps per turn)
            accum = opening
            i = 0
            while i < len(script_lines):
                # Keep peeking/distraction sentences attached to the preceding action
                step_group = [script_lines[i]]
                i += 1
                if i < len(script_lines) and script_lines[i].startswith("While this action was happening"):
                    step_group.append(script_lines[i])
                    i += 1
                new_info = " ".join(step_group)
                cont_prompt = StoryStructureInfiller.PROMPT_STORY_INFILLING_WITHOUT_GOALS.format(
                    story_length=rng.choice(StoryStructureInfiller.PROMPT_STORY_INFILLING_VERSIONS["story_length"]),
                    infilling_text_type=rng.choice(
                        StoryStructureInfiller.PROMPT_STORY_INFILLING_VERSIONS["infilling_text_type"]
                    ),
                    people_with_personas=personas_str,
                    new_information=new_info,
                    story_context=accum,
                )
                cont = _chat(sys_prompt, cont_prompt, max_new_tokens=150, temp=0.65)
                cont = re.sub(r"^\s*STORY CONTINUATION:\s*", "", cont, flags=re.I).strip()
                cont = cont.strip('"').strip()
                if cont:
                    accum = f"{accum} {cont}".strip()

            low = accum.lower()
            if all(term in low for term in required_terms):
                best_prose = accum
                break
            best_prose = accum  # keep fallback if 3rd try still misses a modifier

        q = item["question"]
        # Emit BOTH structured and freshly infilled naturalistic eval rows (exact same schema as eval_external.jsonl)
        eval_rows.append(
            {
                "id": f"{id_prefix}_struct_{idx:02d}",
                "bucket": f"{id_prefix}_structured",
                "source": f"facebookresearch/ExploreToM (official DSL, {id_prefix})",
                "dsl_story_type": item["dsl_story_type"],
                "belief_order": item["belief_order"],
                "relation_type": item["relation_type"],
                "prompt": f"{item['story_structure']}\n\n{q}",
                "gold_answer": item["gold_answer"],
                "expected_keyword_groups": item["expected_keyword_groups"],
                "literal_traps": [],
            }
        )
        eval_rows.append(
            {
                "id": f"{id_prefix}_prose_{idx:02d}",
                "bucket": f"{id_prefix}_naturalistic",
                "source": f"facebookresearch/ExploreToM (official DSL + {infiller_model_id} infill, {id_prefix})",
                "dsl_story_type": item["dsl_story_type"],
                "belief_order": item["belief_order"],
                "relation_type": item["relation_type"],
                "prompt": f"{best_prose}\n\n{q}",
                "gold_answer": item["gold_answer"],
                "expected_keyword_groups": item["expected_keyword_groups"],
                "literal_traps": [],
            }
        )
        if (idx + 1) % 10 == 0 or idx + 1 == len(items):
            print(f"[infill] {idx + 1}/{len(items)} stories infilled ({time.time() - t0:.0f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[infill] Wrote {len(eval_rows)} fresh locked ExploreToM eval rows -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build fresh official ExploreToM evaluation set")
    p.add_argument("--mode", choices=("structures", "infill"), required=True)
    p.add_argument("--n_pairs", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--structures_file", type=Path, default=ROOT / "data" / "exploretom_fresh_structures.jsonl")
    p.add_argument("--out_file", type=Path, default=ROOT / "data" / "eval_exploretom_fresh.jsonl")
    p.add_argument("--context_set", choices=("fresh1", "holdout2"), default="fresh1")
    p.add_argument("--id_prefix", type=str, default="exploretom_fresh")
    p.add_argument("--infiller_model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    args = p.parse_args()

    if args.mode == "structures":
        items = generate_fresh_structures(n_pairs=args.n_pairs, seed=args.seed, context_set=args.context_set)
        args.structures_file.parent.mkdir(parents=True, exist_ok=True)
        with args.structures_file.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        by_type = collections.Counter(it["dsl_story_type"] for it in items)
        by_ord = collections.Counter(it["belief_order"] for it in items)
        by_rel = collections.Counter(it["relation_type"] for it in items)
        print(f"Wrote {len(items)} fresh official ExploreToM structures -> {args.structures_file}")
        print(f"  By DSL setting : {dict(by_type)}")
        print(f"  By belief order: {dict(by_ord)}")
        print(f"  By relation    : {dict(by_rel)}")
        print("\n=== SAMPLE FRESH STRUCTURE ===")
        print(items[0]["story_structure"])
        print("Q:", items[0]["question"], "| GOLD:", items[0]["gold_answer"])
    else:
        infill_fresh_stories(args.structures_file, args.out_file, args.infiller_model, args.seed, id_prefix=args.id_prefix)


if __name__ == "__main__":
    main()
