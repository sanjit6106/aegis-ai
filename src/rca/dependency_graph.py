import networkx as nx

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


class DependencyGraph:

    def build(
        self,
        relationships,
        ranking,
        top_k=10
    ):

        graph = nx.Graph()

        top = ranking.head(top_k)

        selected = set(top["metric"])

        for _, row in top.iterrows():

            graph.add_node(
                row["metric"],
                score=float(
                    row["hypothesis_score"]
                ),
                rank=int(row["rank"])
            )

        for item in relationships:

            source = item["source"]
            target = item["target"]

            if (
                source in selected
                and target in selected
            ):

                graph.add_edge(
                    source,
                    target,
                    weight=item["strength"],
                    correlation=item["correlation"]
                )

        return graph

    def visualize(self, graph, output_path):

        plt.figure(figsize=(12, 9))

        positions = nx.spring_layout(
            graph,
            seed=42
        )

        scores = [
            graph.nodes[node]["score"]
            for node in graph.nodes
        ]

        sizes = [
            700 + score * 25
            for score in scores
        ]

        nx.draw_networkx_nodes(
            graph,
            positions,
            node_size=sizes,
            node_color=scores,
            cmap=plt.cm.Oranges,
            vmin=0,
            vmax=100
        )

        widths = [
            graph[u][v]["weight"] * 3
            for u, v in graph.edges
        ]

        nx.draw_networkx_edges(
            graph,
            positions,
            width=widths,
            alpha=0.5
        )

        nx.draw_networkx_labels(
            graph,
            positions,
            font_size=9
        )

        edge_labels = {
            (u, v): round(
                graph[u][v]["correlation"], 2
            )
            for u, v in graph.edges
        }

        nx.draw_networkx_edge_labels(
            graph,
            positions,
            edge_labels=edge_labels,
            font_size=8
        )

        plt.title(
            "Aegis AI - Metric Association Graph"
        )

        plt.axis("off")
        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()
