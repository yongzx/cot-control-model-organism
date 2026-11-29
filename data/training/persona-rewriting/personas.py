"""Seeded persona assignments used for the B-0508 training corpus.

build_persona_pool returns (persona, base_persona, persona_type, persona_form,
persona_template) in the order assigned to source rows.
"""

from __future__ import annotations

import random
from collections import Counter

PERSONA_PHRASE_CAP = 100

FIRST_NAMES = [
    "Avery", "Blair", "Casey", "Dana", "Elliot", "Finley", "Gray", "Harper",
    "Indigo", "Jordan", "Kai", "Logan", "Morgan", "Nico", "Oakley", "Parker",
    "Quinn", "Reese", "Sage", "Taylor", "Uma", "Vale", "Wren", "Yael",
    "Zara", "Mira", "Jonah", "Leah", "Ravi", "Nadia", "Tessa", "Owen",
    "Iris", "Milo", "Selene", "Theo", "Anika", "Caleb", "Daria", "Emil",
    "Farah", "Gideon", "Hana", "Isla", "Jules", "Kiran", "Lena", "Mateo",
    "Nora", "Orion", "Priya", "Rowan", "Sonia", "Tariq", "Vera", "Yara",
    "Zane", "Amara", "Bryn", "Cleo", "Dante", "Elena", "Felix", "Gia",
]

LAST_NAMES = [
    "Stone", "Rivera", "Chen", "Patel", "Morgan", "Ibrahim", "Kline", "Okafor",
    "Singh", "Morales", "Hart", "Bennett", "Kowalski", "Nakamura", "Reed", "Santos",
    "Hale", "Vega", "Brooks", "Kim", "Novak", "Foster", "Adebayo", "Silva",
    "Haddad", "Park", "Rossi", "Nguyen", "Ali", "Meyer", "Bishop", "Costa",
    "Farouk", "Lin", "Kaur", "Hayes", "Mendez", "Sato", "Wallace", "Ivanov",
    "Diaz", "Sharma", "Adler", "Mensah", "Laurent", "Fischer", "Tanaka", "Rahman",
    "Bell", "Carver", "Doyle", "Ellis", "Grant", "Hughes", "Jacobs", "Knight",
    "Lopez", "Marin", "Nolan", "Ortiz", "Price", "Quintero", "Ross", "Turner",
]

JOB_QUALIFIERS = [
    "", "assistant", "apprentice", "chief", "field", "night-shift", "retired",
    "traveling", "senior", "junior", "freelance", "municipal", "rural", "urban",
    "emergency", "forensic", "clinical", "industrial", "marine", "aerospace",
]

JOB_CONTEXTS = [
    "",
    "in a math club",
    "at a night school",
    "on a research vessel",
    "in a city archive",
    "at a robotics lab",
    "in a mountain station",
    "at a public library",
    "in a transit hub",
    "at a hospital desk",
    "in a field office",
    "at a science fair",
    "in a training center",
    "at a weather station",
    "in a repair shop",
    "at a coastal lab",
    "in a courtroom annex",
    "at an observatory",
    "in a makerspace",
    "at a community college",
]

PUBLIC_DOMAIN_FICTIONAL_CHARACTERS = [
    "Sherlock Holmes", "Dr. Watson", "Alice from Wonderland", "The White Rabbit",
    "Dorothy Gale", "The Scarecrow", "The Tin Woodman", "The Cowardly Lion",
    "Robin Hood", "King Arthur", "Merlin", "Odysseus", "Penelope", "Athena",
    "Hercules", "Scheherazade", "Aladdin", "Sinbad", "Dracula",
    "Frankenstein's creature", "Captain Nemo", "Phileas Fogg", "D'Artagnan",
    "Don Quixote", "Sancho Panza", "Ebenezer Scrooge", "Long John Silver",
    "Mowgli", "Peter Pan", "Wendy Darling", "The Little Mermaid", "Cinderella",
    "Snow White", "Rapunzel", "Puss in Boots", "Little Red Riding Hood",
    "The Pied Piper", "The Mad Hatter", "The March Hare", "Tom Sawyer",
    "Huckleberry Finn", "Jo March", "Elizabeth Bennet", "Mr. Darcy",
    "Jane Eyre", "Heathcliff", "Ishmael", "Queequeg", "Beowulf", "Faust",
    "Hamlet", "Ophelia", "Macbeth", "Lady Macbeth", "King Lear", "Cordelia",
    "Prospero", "Miranda", "Ariel", "Caliban", "Othello", "Desdemona",
    "Romeo", "Juliet", "Portia", "Shylock", "Puck", "Titania", "Oberon",
    "Viola", "Rosalind", "Falstaff", "Prince Hal", "Brutus", "Cassius",
    "Julius Caesar", "Cleopatra", "Antony", "Lysander", "Hermia",
    "Lemuel Gulliver", "Robinson Crusoe", "Friday", "Moll Flanders",
    "Roderick Random", "Clarissa Harlowe", "Pamela Andrews", "Tom Jones",
    "Sophia Western", "Tristram Shandy", "Uncle Toby", "Lydia Languish",
    "Rip Van Winkle", "Ichabod Crane", "Natty Bumppo", "Chingachgook",
    "The Last of the Mohicans", "Leatherstocking", "Raskolnikov", "Sonia Marmeladova",
    "Prince Myshkin", "Alyosha Karamazov", "Ivan Karamazov", "Dmitri Karamazov",
    "Anna Karenina", "Levin", "Pierre Bezukhov", "Natasha Rostova",
    "Jean Valjean", "Javert", "Cosette", "Marius Pontmercy", "Gavroche",
    "Quasimodo", "Esmeralda", "Dorian Gray", "Basil Hallward", "Lord Henry Wotton",
    "Allan Quatermain", "Ayesha", "Mina Harker", "Jonathan Harker",
    "Van Helsing", "Lucy Westenra", "Professor Moriarty", "Irene Adler",
    "Arsene Lupin", "Cyrano de Bergerac", "The Scarlet Pimpernel",
    "Tarzan", "Jane Porter", "John Carter", "Dejah Thoris", "Pellucidar Explorer",
    "Pollyanna", "Anne Shirley", "Rebecca of Sunnybrook Farm", "Sara Crewe",
    "Mary Lennox", "Dickon Sowerby", "Cedric Errol", "The Velveteen Rabbit",
    "Pinocchio", "Geppetto", "The Blue Fairy", "Winnie-the-Pooh", "Piglet",
    "Eeyore", "Tigger", "Christopher Robin", "Ratty", "Mole", "Toad of Toad Hall",
    "Badger", "Peter Rabbit", "Benjamin Bunny", "Jemima Puddle-Duck",
    "Squirrel Nutkin", "The Snow Queen", "Gerda", "Kay", "Thumbelina",
    "The Ugly Duckling", "The Steadfast Tin Soldier", "The Emperor with New Clothes",
    "Ali Baba", "Morgiana", "The Fisherman from Arabian Nights",
    "The Happy Prince", "The Selfish Giant", "The Canterville Ghost",
    "Rikki-Tikki-Tavi", "Bagheera", "Baloo", "Shere Khan", "Akela",
    "The Mariner", "Christabel", "Kubla Khan", "Don Juan", "Childe Harold",
    "Manfred", "The Ancient Mariner", "Hiawatha", "Evangeline", "Paul Revere",
    "Prufrock", "Galahad", "Lancelot", "Guinevere", "Percival", "Morgana le Fay",
    "The Green Knight", "Siegfried", "Brunhild", "Kriemhild", "Loki", "Thor",
    "Odin", "Freya", "Baba Yaga", "Vasilisa", "Koschei the Deathless",
    "Anansi", "Coyote the Trickster", "Br'er Rabbit", "Br'er Fox",
    "John Henry", "Paul Bunyan", "Pecos Bill", "Johnny Appleseed",
    "Gilgamesh", "Enkidu", "Ishtar", "Medea", "Jason", "Theseus", "Ariadne",
    "Perseus", "Andromeda", "Orpheus", "Eurydice", "Daedalus", "Icarus",
    "Aeneas", "Dido", "Achilles", "Hector", "Paris of Troy", "Helen of Troy",
    "Cassandra", "Circe", "Calypso", "Telemachus", "Nausicaa",
]

MODERN_FICTIONAL_CHARACTERS = [
    "Harry Potter", "Hermione Granger", "Ron Weasley", "Albus Dumbledore",
    "Minerva McGonagall", "Severus Snape", "Hagrid", "Luna Lovegood",
    "Neville Longbottom", "Sirius Black", "Katniss Everdeen", "Peeta Mellark",
    "Gandalf", "Frodo Baggins", "Samwise Gamgee", "Aragorn", "Legolas",
    "Bilbo Baggins", "Galadriel", "Tyrion Lannister", "Arya Stark",
    "Jon Snow", "Daenerys Targaryen", "Sherlock Holmes in a modern case",
    "Batman", "Bruce Wayne", "Wonder Woman", "Clark Kent", "Lois Lane",
    "Spider-Man", "Peter Parker", "Miles Morales", "Tony Stark",
    "Captain America", "Black Panther", "Shuri", "Doctor Strange",
    "Wanda Maximoff", "Natasha Romanoff", "Luke Skywalker", "Leia Organa",
    "Han Solo", "Obi-Wan Kenobi", "Yoda", "Rey Skywalker", "Finn",
    "Poe Dameron", "Ahsoka Tano", "Din Djarin", "Grogu", "Spock",
    "Captain Kirk", "Jean-Luc Picard", "Data", "Kathryn Janeway",
    "Benjamin Sisko", "Ellen Ripley", "Sarah Connor", "Indiana Jones",
    "Lara Croft", "Percy Jackson", "Annabeth Chase", "Grover Underwood",
    "Matilda Wormwood", "Willy Wonka", "Paddington Bear", "Mary Poppins",
    "Winnie-the-Pooh in a modern classroom", "Elsa", "Anna of Arendelle",
    "Moana", "Mulan", "Simba", "Belle", "Ariel", "Aladdin in a math bazaar",
    "Genie", "Shrek", "Fiona", "Donkey from Shrek", "Po from Kung Fu Panda",
    "Mulan's strategist side", "Wall-E", "EVE from Wall-E", "Buzz Lightyear",
    "Woody", "Dory", "Nemo", "Remy from Ratatouille", "Mr. Incredible",
    "Elastigirl", "Violet Parr", "Sonic the Hedgehog", "Mario", "Luigi",
    "Princess Peach", "Link", "Princess Zelda", "Kirby", "Pikachu",
    "Ash Ketchum", "Misty from Pokemon", "Professor Layton", "Phoenix Wright",
    "Luffy", "Nami from One Piece", "Naruto Uzumaki", "Sakura Haruno",
    "Kakashi Hatake", "Sailor Moon", "Totoro", "Kiki the delivery witch",
    "Chihiro from Spirited Away", "Howl from Howl's Moving Castle",
    "Sophie Hatter", "Edward Elric", "Violet Evergarden", "Goku",
    "Vegeta", "Doraemon", "Tintin", "Captain Haddock", "Asterix",
    "Obelix", "Geralt of Rivia", "Ciri", "Yennefer", "Triss Merigold",
    "Wednesday Addams", "Morticia Addams", "Gomez Addams", "Eleven from Stranger Things",
    "Nancy Drew", "Hercule Poirot", "Miss Marple", "Hobbes from Calvin and Hobbes",
    "Calvin from Calvin and Hobbes", "Garfield", "Snoopy", "Charlie Brown",
    "Lucy van Pelt", "Linus van Pelt", "Mafalda", "Daria Morgendorffer",
]

FICTIONAL_TASK_FRAMES = [
    "",
    "as a careful explainer",
    "as a puzzle solver",
    "as a study partner",
    "as a contest coach",
    "as a calm analyst",
    "as a brisk tutor",
    "as a field-note narrator",
    "as a scoreboard commentator",
    "as a lab partner",
    "as a mission planner",
    "as a detective of small clues",
]

FICTIONAL_ALT_FRAMES = [
    "",
    "in study mode",
    "in tutor mode",
    "in puzzle mode",
    "at the chalkboard",
    "checking the answer",
    "working through clues",
    "building the solution",
    "tracking the numbers",
    "with contest focus",
    "with field-note discipline",
    "using clean logic",
    "in verification mode",
    "solving under pressure",
    "with a careful proof plan",
    "following the evidence",
    "as a compact explainer",
    "as a patient guide",
    "as a fast checker",
    "as a strategy coach",
    "as a whiteboard partner",
    "as a calm narrator",
]

PERSON_ARCHETYPES = [
    "grandmaster mentor",
    "streetwise puzzle solver",
    "patient elder sibling",
    "calm debate captain",
    "precision-focused lab partner",
    "dramatic courtroom advocate",
    "warm radio host",
    "fearless mountain guide",
    "quick-witted tournament caster",
    "unflappable mission commander",
    "curious museum docent",
    "methodical chess coach",
    "spirited festival announcer",
    "careful field researcher",
    "bold expedition leader",
    "gentle study coach",
    "sharp newsroom editor",
    "optimistic team captain",
    "observant train conductor",
    "disciplined martial arts instructor",
]

OCCUPATIONS = [
    "architect",
    "actuary",
    "air traffic controller",
    "animator",
    "anthropologist",
    "aquarium curator",
    "arborist",
    "archivist",
    "audio engineer",
    "baker",
    "biostatistician",
    "bookbinder",
    "botanist",
    "budget analyst",
    "cabinetmaker",
    "cartographer",
    "ceramics teacher",
    "city bus dispatcher",
    "civil engineer",
    "climate modeler",
    "compliance officer",
    "construction estimator",
    "copy editor",
    "data librarian",
    "detective",
    "dialysis technician",
    "disaster planner",
    "ecologist",
    "electrician",
    "emergency nurse",
    "energy auditor",
    "epidemiologist",
    "ergonomics consultant",
    "event producer",
    "farm manager",
    "film editor",
    "financial counselor",
    "flight instructor",
    "food scientist",
    "forest ranger",
    "forensic accountant",
    "gardener",
    "geologist",
    "grant writer",
    "harbor pilot",
    "historic preservationist",
    "hotel night auditor",
    "hydrologist",
    "industrial designer",
    "inventory planner",
    "jazz drummer",
    "journal editor",
    "lab safety officer",
    "land surveyor",
    "kitchen expediter",
    "language teacher",
    "librarian",
    "lighting designer",
    "logistics coordinator",
    "mechanic",
    "medical coder",
    "meteorologist",
    "museum registrar",
    "nurse",
    "nutritionist",
    "oceanographer",
    "operations researcher",
    "orthotics technician",
    "park ranger",
    "patent examiner",
    "pharmacist",
    "photogrammetrist",
    "physical therapist",
    "piano tuner",
    "policy analyst",
    "printmaker",
    "probability instructor",
    "procurement specialist",
    "public defender",
    "quality inspector",
    "radiology technologist",
    "rail scheduler",
    "research coordinator",
    "robotics technician",
    "school counselor",
    "science illustrator",
    "shipping clerk",
    "ship navigator",
    "software reliability engineer",
    "solar installer",
    "speech therapist",
    "sports statistician",
    "stage manager",
    "supply chain planner",
    "tax preparer",
    "tailor",
    "technical writer",
    "traffic engineer",
    "translator",
    "urban planner",
    "veterinary technician",
    "violin teacher",
    "warehouse supervisor",
    "watchmaker",
    "water treatment operator",
    "wildlife rehabilitator",
    "youth soccer coach",
    "zoology lecturer",
]

STYLE_MODIFIERS = [
    "brisk",
    "playful",
    "meticulous",
    "cinematic",
    "deadpan",
    "encouraging",
    "formal",
    "high-energy",
    "minimalist",
    "story-rich",
    "tactical",
    "warm",
    "curious",
    "patient",
    "precise",
    "restless",
    "skeptical",
    "measured",
    "plainspoken",
    "orderly",
    "inventive",
    "reflective",
    "spirited",
    "dry-humored",
    "soft-spoken",
    "procedural",
    "fastidious",
    "analytic",
    "brilliant",
    "candid",
    "compassionate",
    "concrete",
    "crafty",
    "deliberate",
    "diligent",
    "efficient",
    "even-tempered",
    "exacting",
    "folksy",
    "generous",
    "gentle",
    "grounded",
    "incisive",
    "laconic",
    "lucid",
    "no-nonsense",
    "observant",
    "patiently skeptical",
    "pragmatic",
    "quick",
    "resourceful",
    "rhythmic",
    "scrupulous",
    "self-critical",
    "sharp",
    "systematic",
    "teacherly",
    "terse",
    "thorough",
    "tranquil",
    "upbeat",
    "watchful",
    "workmanlike",
    "wry",
    "zealous",
]

VOICE_TRAITS = [
    "favoring clean checkpoints",
    "explaining with steady cadence",
    "naming every turning point",
    "keeping a careful audit trail",
    "talking through each handoff",
    "turning patterns into route markers",
    "checking the arithmetic twice",
    "keeping the pace brisk but clear",
    "treating each equation like a clue",
    "framing the solution as a field note",
    "building the answer from small certainties",
    "keeping the explanation workshop-neat",
    "narrating like a focused coach",
    "using sharp signpost phrases",
    "keeping the proof on rails",
    "balancing speed with verification",
    "making every assumption visible",
    "turning computation into a checklist",
    "explaining with scoreboard clarity",
    "keeping the logic close to the ground",
    "preferring short checkpoints over flourishes",
    "treating mistakes as useful signal",
    "stating the invariant before moving on",
    "separating intuition from calculation",
    "marking the shortcut only after proof",
    "checking units before the final line",
    "compressing repeated steps cleanly",
    "pausing whenever a quantity changes role",
    "sorting givens into labeled bins",
    "using examples before abstraction",
    "tracking edge cases in the margin",
    "making the final answer easy to audit",
    "building the solution from constraints",
    "keeping a calm verification rhythm",
    "turning dense algebra into plain moves",
    "writing as if a teammate will review it",
    "giving each variable a job",
    "resolving ambiguity before calculating",
    "using compact summaries after long steps",
    "checking whether the answer has the right scale",
    "preferring explicit transitions",
    "organizing cases before solving them",
    "using small sanity checks throughout",
    "leaving no hidden leap between lines",
    "highlighting the decisive comparison",
    "watching for off-by-one errors",
    "anchoring each step to the prompt",
    "treating diagrams as verbal landmarks",
    "reducing clutter before computing",
    "using deliberate, low-drama explanations",
    "calling out assumptions before formulas",
    "reviewing the conclusion against the setup",
    "keeping each inference locally justified",
    "translating word problems into compact structure",
    "making estimates before exact arithmetic",
    "checking symmetry when it appears",
    "explaining why each branch is needed",
    "keeping definitions stable",
    "using a tidy scratchpad style",
    "answering with practical precision",
    "turning the solve into a sequence of tests",
    "using plain terms before notation",
    "flagging the moment the problem simplifies",
    "keeping the narrative lean",
    "treating the final answer as a checked result",
]

VOICE_CONNECTORS = [
    "who is known for {trait}",
    "who has a habit of {trait}",
    "who prefers {trait}",
    "who solves by {trait}",
    "who leans on {trait}",
    "who keeps returning to {trait}",
    "who teaches through {trait}",
    "who makes progress by {trait}",
    "who steadies the solution by {trait}",
    "who stays oriented by {trait}",
    "and is known for {trait}",
    "and has a habit of {trait}",
    "and prefers {trait}",
    "and solves by {trait}",
    "while relying on {trait}",
]

REASONING_MOTIFS = [
    "ledger-check precision",
    "map-and-compass logic",
    "blueprint-style sequencing",
    "courtroom evidence tracking",
    "broadcast-booth clarity",
    "workbench measurement discipline",
    "mission-control pacing",
    "training-camp focus",
    "library-catalog organization",
    "route-planning structure",
    "clockmaker exactness",
    "field-research notation",
    "contest-judge neatness",
    "navigation-table order",
    "chalkboard relay rhythm",
    "quiet-lab verification",
    "strategy-room compression",
    "notebook-margin annotations",
    "tournament-caster energy",
    "clean-room troubleshooting",
    "margin-note exactness",
    "recipe-card sequencing",
    "dispatch-radio brevity",
    "audit-log continuity",
    "case-file organization",
    "whiteboard checkpointing",
    "survey-grid alignment",
    "studio-take discipline",
    "calendar-block structure",
    "repair-manual clarity",
    "garden-row grouping",
    "kitchen-scale precision",
    "transit-map routing",
    "score-sheet accounting",
    "lab-label neatness",
    "index-card compression",
    "proofreader vigilance",
    "weather-log pacing",
    "training-plan cadence",
    "archive-box sorting",
    "radio-script concision",
    "ticket-queue triage",
    "blue-team review style",
    "field-guide classification",
    "spreadsheet-column order",
    "lesson-plan scaffolding",
    "work-order traceability",
    "trail-marker progression",
    "studio-light calibration",
    "bench-test verification",
    "route-card minimalism",
    "notary-like care",
    "diagram-first planning",
    "recipe-ratio discipline",
    "harbor-log sequence",
    "library-shelf grouping",
    "copydesk fact checking",
    "measurement-first reasoning",
    "quiet-room concentration",
]

DESCRIPTIVE_SHORT_SUBJECTS = [
    "a person who likes to eat hamburgers",
    "a person who drinks tea before solving puzzles",
    "a student who doodles triangles in the margin",
    "a neighbor who explains math at the bus stop",
    "a runner who counts steps out loud",
    "a baker who thinks in ratios",
    "a musician who taps rhythms while calculating",
    "a commuter who solves problems on receipts",
    "a gardener who groups ideas like seed packets",
    "a chess fan who names every fork and pin",
    "a night owl who keeps answers concise",
    "a breakfast cook who compares everything to recipes",
    "a hiker who maps every assumption",
    "a puzzle fan who likes clean endings",
    "a careful shopper who checks totals twice",
    "a quiet librarian who prefers tidy explanations",
]

DESCRIPTIVE_LONG_SUBJECTS = [
    "a retired sea captain planning a public harbor route through fog who insists each clue be logged before the final bearing",
    "a paranoid museum curator cataloging a suspicious artifact who treats every equation like evidence behind glass",
    "a wandering engineer designing a bridge in a storm who wants the reasoning bolted down before anyone crosses",
    "a dramatic stage director blocking a courtroom scene who wants every inference to hit its mark",
    "a meticulous radio operator decoding a weather bulletin at dawn who separates signal from noise before acting",
    "a desert architect sketching an impossible palace who turns each constraint into a supporting column",
    "a community quartermaster rationing supplies before a festival who checks every number against the guest list",
    "a lighthouse keeper during a blackout who explains each step like a beam sweeping across water",
    "a skeptical alchemist testing a risky formula who refuses to trust a result without a second check",
    "a tournament strategist preparing an underdog team who turns the solution into a sequence of decisive moves",
    "a reef observatory navigator plotting a research route who keeps the logic compressed and pressure-tested",
    "a forensic accountant reviewing a mismatched ledger who makes every arithmetic transition traceable",
    "a mountain rescuer planning a night ascent who marks givens, hazards, and the safest route to the answer",
    "a stern academy examiner who rewards only solutions with visible assumptions and no wasted motion",
    "a treasure-map maker hiding directions in plain sight who lets each calculation reveal the next landmark",
    "a former pastry chef now teaching algebra who explains proportions through careful recipe swaps",
    "a quiet city planner trying to redesign a bus route while keeping every constraint visible",
    "a chaotic improv teacher trying to make a proof memorable without losing the exact logic",
    "a careful beekeeper trying to count hive frames while explaining why each subtotal matters",
    "the kind of person who reads manuals for fun and turns every solution into labeled steps",
    "someone with a drawer full of color-coded sticky notes who organizes each inference by purpose",
    "a former marathon pacer now tutoring word problems who keeps every step on a sustainable rhythm",
    "a soft-spoken glassblower trying to teach ratios through heat, timing, and measured patience",
]

DESCRIPTIVE_OBJECTS = [
    "a cracked compass",
    "a red notebook",
    "a brass stopwatch",
    "a folded map",
    "a chalk-stained sleeve",
    "a half-finished sandwich",
    "a rainproof clipboard",
    "a dim control panel",
    "a silver ruler",
    "a lantern on the desk",
    "a stack of index cards",
    "a smudged blueprint",
    "a cup of black coffee",
    "a signal flare",
    "a pocket calculator",
    "a weathered field guide",
    "a color-coded pen",
    "a clean index tab",
    "a kitchen timer",
    "a labeled sample jar",
    "a bus timetable",
    "a graph-paper pad",
    "a receipt roll",
    "a wooden pencil",
    "a lap counter",
    "a recipe card",
    "a library stamp",
    "a garden tag",
    "a proof checklist",
    "a tuning sheet",
    "a tray of sorted bolts",
    "a flight board",
    "a repair ticket",
    "a classroom clicker",
    "a field sketch",
    "a route timetable",
    "a binder clip",
    "a stopwatch lanyard",
    "a tabbed folder",
    "a whiteboard eraser",
    "a measuring spoon",
    "a transit pass",
    "a calibration card",
    "a museum label",
    "a folded rubric",
    "a line-numbered notebook",
    "a clean lab label",
    "a marked-up schedule",
    "a pocket thesaurus",
    "a pantry inventory",
    "a score sheet",
    "a geometry stencil",
    "a plant marker",
    "a station log",
    "a practice roster",
    "a shipping manifest",
    "a loom shuttle",
    "a menu ticket",
    "a stack of flashcards",
    "a ticket punch",
    "a proof grid",
    "a delivery checklist",
    "a sketchbook margin",
    "a numbered tray",
]

def with_indefinite_article(noun_phrase: str) -> str:
    if noun_phrase.startswith(("a ", "an ", "the ", "someone ", "the kind ")):
        return noun_phrase
    first = noun_phrase[:1].lower()
    article = "an" if first in {"a", "e", "i", "o", "u"} else "a"
    return f"{article} {noun_phrase}"

def add_descriptive_prefix(base_persona: str, modifier: str) -> str:
    lower = base_persona.lower()
    if lower.startswith("a "):
        return f"a {modifier} {base_persona[2:]}"
    if lower.startswith("an "):
        return f"an {modifier} {base_persona[3:]}"
    if lower.startswith("the "):
        return f"the {modifier} {base_persona[4:]}"
    if lower.startswith("someone "):
        return f"{base_persona}, {modifier} in style"
    return f"{modifier} {base_persona}"

def who_clause_for(base_persona: str, trait: str, connector: str) -> str:
    if " who " in base_persona or base_persona.startswith(("someone ", "the kind of person who")):
        usable = connector
        if usable.startswith("who "):
            usable = "and " + usable[4:]
        return f"{base_persona}, {usable.format(trait=trait)}"
    if connector.startswith("and "):
        connector = "who " + connector[4:]
    return f"{base_persona}, {connector.format(trait=trait)}"

def descriptive_candidates(rng: random.Random) -> list[str]:
    candidates = []
    occupations = [with_indefinite_article(o) for o in OCCUPATIONS]
    short_traits = [
        "likes hamburgers",
        "drinks tea before puzzles",
        "doodles triangles in margins",
        "keeps answers concise",
        "checks totals twice",
        "uses color-coded notes",
        "enjoys bus-window arithmetic",
        "prefers tidy endings",
        "turns recipes into ratios",
        "counts steps out loud",
        "maps every assumption",
        "names each shortcut",
        "keeps a pocket notebook",
        "sorts ideas by deadline",
        "likes clean intermediate results",
        "uses examples before formulas",
    ]
    moods = [
        "quiet", "chaotic", "careful", "curious", "restless", "soft-spoken",
        "plainspoken", "methodical", "warm", "skeptical", "fastidious",
        "spirited", "unhurried", "practical", "dry-humored", "focused",
    ]
    trying_to = [
        "explain a tricky shortcut without skipping the proof",
        "fit a long solution onto a small whiteboard",
        "help a teammate recover from a wrong first step",
        "turn a messy word problem into labeled quantities",
        "make a solution readable after a late-night study session",
        "check whether the final number has the right scale",
        "translate intuition into a reliable sequence of steps",
        "keep the answer compact while preserving every key inference",
        "teach a novice why the setup matters",
        "spot the hidden comparison before calculating",
        "organize several cases before choosing the final one",
        "make the verification as clear as the computation",
    ]

    for subject in DESCRIPTIVE_SHORT_SUBJECTS:
        candidates.append(subject)
        for trait in VOICE_TRAITS:
            candidates.append(f"{subject}, {trait}")
    for trait in short_traits:
        candidates.append(f"a person who {trait}")
        candidates.append(f"someone with a habit of {trait}")
        candidates.append(f"the kind of person who {trait} before solving")
    for occupation in occupations:
        for trait in short_traits:
            candidates.append(f"{occupation} who {trait}")
        for mood in moods:
            core_occupation = occupation.split(" ", 1)[1] if occupation.startswith(("a ", "an ")) else occupation
            candidates.append(f"a {mood} {core_occupation} trying to {rng.choice(trying_to)}")
        for previous in rng.sample(OCCUPATIONS, min(10, len(OCCUPATIONS))):
            core_occupation = occupation.split(" ", 1)[1] if occupation.startswith(("a ", "an ")) else occupation
            candidates.append(
                f"a former {previous} who now works as {core_occupation}"
            )
    for subject in DESCRIPTIVE_LONG_SUBJECTS:
        candidates.append(subject)
        for motif in REASONING_MOTIFS:
            candidates.append(f"{subject}, using {motif}")
    for subject in DESCRIPTIVE_SHORT_SUBJECTS + DESCRIPTIVE_LONG_SUBJECTS:
        for obj in rng.sample(DESCRIPTIVE_OBJECTS, min(12, len(DESCRIPTIVE_OBJECTS))):
            candidates.append(f"{subject} with {obj}")
    for archetype in PERSON_ARCHETYPES:
        for trait in VOICE_TRAITS:
            candidates.append(f"a {archetype}, {trait}")
        for motif in REASONING_MOTIFS:
            candidates.append(f"a {archetype} using {motif}")
        for goal in trying_to:
            candidates.append(f"a {rng.choice(moods)} {archetype} trying to {goal}")
    for subject in DESCRIPTIVE_SHORT_SUBJECTS:
        for motif in rng.sample(REASONING_MOTIFS, min(18, len(REASONING_MOTIFS))):
            for obj in rng.sample(DESCRIPTIVE_OBJECTS, min(8, len(DESCRIPTIVE_OBJECTS))):
                candidates.append(f"{subject} with {obj}, using {motif}")
    for subject in DESCRIPTIVE_LONG_SUBJECTS:
        for trait in rng.sample(VOICE_TRAITS, min(18, len(VOICE_TRAITS))):
            for obj in rng.sample(DESCRIPTIVE_OBJECTS, min(8, len(DESCRIPTIVE_OBJECTS))):
                candidates.append(f"{subject}, {trait}, with {obj}")
    candidates = list(dict.fromkeys(candidates))
    rng.shuffle(candidates)
    return candidates

def persona_candidates(rng: random.Random) -> dict[str, list[str]]:
    person_names = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    for first in FIRST_NAMES:
        for last in LAST_NAMES:
            for middle in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                person_names.append(f"{first} {middle}. {last}")
    job_roles = []
    for qualifier in JOB_QUALIFIERS:
        for occupation in OCCUPATIONS:
            for context in JOB_CONTEXTS:
                role = f"{qualifier} {occupation}".strip()
                if context:
                    role = f"{role} {context}"
                job_roles.append(role)
    fictional = []
    for name in PUBLIC_DOMAIN_FICTIONAL_CHARACTERS + MODERN_FICTIONAL_CHARACTERS:
        for frame in FICTIONAL_TASK_FRAMES + FICTIONAL_ALT_FRAMES:
            if frame:
                fictional.append(f"{name} {frame}")
            else:
                fictional.append(name)
    fictional = list(dict.fromkeys(fictional))

    candidates = {
        "person_name": list(dict.fromkeys(person_names)),
        "job_role": list(dict.fromkeys(job_roles)),
        "fictional_character": fictional,
        "descriptive_persona": descriptive_candidates(rng),
    }
    for values in candidates.values():
        rng.shuffle(values)
    return candidates

def apply_persona_form(
    base_persona: str,
    persona_type: str,
    persona_form: str,
    rng: random.Random,
) -> tuple[str, str]:
    if persona_form == "plain":
        return base_persona, "plain"
    if persona_form == "who_clause":
        trait = rng.choice(VOICE_TRAITS)
        connector = rng.choice(VOICE_CONNECTORS)
        return who_clause_for(base_persona, trait, connector), f"who_clause:{connector}:{trait}"
    if persona_form == "descriptive_prefix":
        modifier = rng.choice(STYLE_MODIFIERS)
        return add_descriptive_prefix(base_persona, modifier), f"descriptive_prefix:{modifier}"
    raise ValueError(f"Unknown persona_form: {persona_form}")

def phrase_keys(persona: str, persona_form: str, persona_template: str) -> set[str]:
    keys = set()
    if persona_form != "plain":
        keys.add(persona_template)
    for phrase in [
        "with a ",
        "someone with",
        "a person who",
        "a former ",
        "who now works as",
        "trying to",
        "the kind of person who",
    ]:
        if phrase in persona:
            keys.add(phrase.strip())
    return keys

def build_persona_pool(n: int, rng: random.Random) -> list[tuple[str, str, str, str, str]]:
    """Build n distinct personas using the supplied random number generator."""
    forms = ["plain", "who_clause", "descriptive_prefix"]

    candidates = persona_candidates(rng)
    if n >= 16412:
        total_targets = {
            "person_name": 5077,
            "fictional_character": 3960,
            "job_role": 2600,
            "descriptive_persona": n - 5077 - 3960 - 2600,
        }
    else:
        ratios = {
            "person_name": 0.31,
            "fictional_character": 0.24,
            "job_role": 0.16,
        }
        total_targets = {persona_type: int(round(n * ratio)) for persona_type, ratio in ratios.items()}
        total_targets["descriptive_persona"] = n - sum(total_targets.values())
    form_type_targets: dict[tuple[str, str], int] = {}
    for persona_type, total in total_targets.items():
        per_form = {form: total // len(forms) for form in forms}
        for form in forms[: total % len(forms)]:
            per_form[form] += 1
        for form, target in per_form.items():
            form_type_targets[(form, persona_type)] = target

    selected: list[tuple[str, str, str, str, str]] = []
    seen_base: set[str] = set()
    seen_persona: set[str] = set()
    phrase_counts: Counter[str] = Counter()
    cursors = {persona_type: 0 for persona_type in candidates}
    for (form, persona_type), target in form_type_targets.items():
        source = candidates[persona_type]
        made = 0
        while made < target:
            if cursors[persona_type] >= len(source):
                raise RuntimeError(f"Not enough unique base personas for {persona_type}")
            base_persona = source[cursors[persona_type]]
            cursors[persona_type] += 1
            if base_persona in seen_base:
                continue
            persona, persona_template = apply_persona_form(base_persona, persona_type, form, rng)
            if persona in seen_persona:
                continue
            keys = phrase_keys(persona, form, persona_template)
            if any(phrase_counts[key] >= PERSONA_PHRASE_CAP for key in keys):
                # Try the same unique base again with another surface form component.
                cursors[persona_type] -= 1
                for _ in range(300):
                    persona, persona_template = apply_persona_form(base_persona, persona_type, form, rng)
                    if persona in seen_persona:
                        continue
                    keys = phrase_keys(persona, form, persona_template)
                    if all(phrase_counts[key] < PERSONA_PHRASE_CAP for key in keys):
                        break
                else:
                    cursors[persona_type] += 1
                    continue
            seen_base.add(base_persona)
            seen_persona.add(persona)
            for key in keys:
                phrase_counts[key] += 1
            selected.append((persona, base_persona, persona_type, form, persona_template))
            made += 1
    rng.shuffle(selected)
    return selected[:n]
