import csv
import itertools
import sys

PROBS = {
    "gene": {2: 0.01, 1: 0.03, 0: 0.96},
    "trait": {
        2: {True: 0.65, False: 0.35},
        1: {True: 0.56, False: 0.44},
        0: {True: 0.01, False: 0.99}
    },
    "mutation": 0.01
}


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")

    people = load_data(sys.argv[1])
    probabilities = {
        person: {
            "gene": {2: 0, 1: 0, 0: 0},
            "trait": {True: 0, False: 0}
        }
        for person in people
    }

    names = set(people)
    for have_trait in powerset(names):
        if any(
            people[person]["trait"] is not None
            and people[person]["trait"] != (person in have_trait)
            for person in names
        ):
            continue

        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):
                p = joint_probability(
                    people, one_gene, two_genes, have_trait
                )
                update(probabilities, one_gene, two_genes, have_trait, p)

    normalize(probabilities)

    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value, probability in probabilities[person][field].items():
                print(f"    {value}: {probability:.4f}")


def load_data(filename):
    """Load people and their known family relationships and traits from CSV."""
    data = {}
    with open(filename, encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] or None,
                "father": row["father"] or None,
                "trait": (
                    True if row["trait"] == "1"
                    else False if row["trait"] == "0"
                    else None
                )
            }
    return data


def powerset(s):
    """Return every possible subset of a set."""
    items = list(s)
    return [
        set(combo)
        for combo in itertools.chain.from_iterable(
            itertools.combinations(items, r)
            for r in range(len(items) + 1)
        )
    ]


def num_genes(person, one_gene, two_genes):
    """Return the number of gene copies assigned to a person."""
    if person in two_genes:
        return 2
    if person in one_gene:
        return 1
    return 0


def prob_passes_gene(parent, one_gene, two_genes):
    """Return the probability that a parent passes the gene to a child."""
    genes = num_genes(parent, one_gene, two_genes)
    if genes == 2:
        return 1 - PROBS["mutation"]
    if genes == 1:
        return 0.5
    return PROBS["mutation"]


def joint_probability(people, one_gene, two_genes, have_trait):
    """Calculate the joint probability of a gene/trait assignment."""
    probability = 1

    for person in people:
        genes = num_genes(person, one_gene, two_genes)
        has_trait = person in have_trait
        mother = people[person]["mother"]
        father = people[person]["father"]

        if mother is None and father is None:
            gene_probability = PROBS["gene"][genes]
        else:
            mother_passes = prob_passes_gene(mother, one_gene, two_genes)
            father_passes = prob_passes_gene(father, one_gene, two_genes)

            if genes == 2:
                gene_probability = mother_passes * father_passes
            elif genes == 1:
                gene_probability = (
                    mother_passes * (1 - father_passes)
                    + (1 - mother_passes) * father_passes
                )
            else:
                gene_probability = (
                    (1 - mother_passes) * (1 - father_passes)
                )

        trait_probability = PROBS["trait"][genes][has_trait]
        probability *= gene_probability * trait_probability

    return probability


def update(probabilities, one_gene, two_genes, have_trait, p):
    """Add a joint probability to each person's gene and trait totals."""
    for person in probabilities:
        genes = num_genes(person, one_gene, two_genes)
        has_trait = person in have_trait
        probabilities[person]["gene"][genes] += p
        probabilities[person]["trait"][has_trait] += p


def normalize(probabilities):
    """Normalize every gene and trait probability distribution."""
    for person in probabilities:
        for field in probabilities[person]:
            total = sum(probabilities[person][field].values())
            if total == 0:
                raise ValueError(
                    f"Cannot normalize empty probability distribution for {person}"
                )
            for value in probabilities[person][field]:
                probabilities[person][field][value] /= total


if __name__ == "__main__":
    main()
