from extractivelyguidedgeneration.experiments.squad import main as squad_main
from extractivelyguidedgeneration.experiments.legalbench import main as legalbench_main
from extractivelyguidedgeneration.experiments.universalner import main as universalner_main
from extractivelyguidedgeneration.experiments.factsgroundingpublic import main as factsgroundingpublic_main
from extractivelyguidedgeneration.experiments.oarelatedwork import main as oarelatedwork_main
from extractivelyguidedgeneration.experiments.oarelatedwork_anchors import main as oarelatedwork_anchors_main

import sys


def main():
    first_argument = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]  # Remove the first argument

    if first_argument == "squad":
        squad_main()
    elif first_argument == "legalbench":
        legalbench_main()
    elif first_argument == "universalner":
        universalner_main()
    elif first_argument == "factsgroundingpublic":
        factsgroundingpublic_main()
    elif first_argument=="oarelatedwork":
        oarelatedwork_main()
    elif first_argument == "oarelatedwork_anchors":
        oarelatedwork_anchors_main()
    else:
        print(f"Unknown experiment: {first_argument}")


if __name__ == "__main__":
    main()
