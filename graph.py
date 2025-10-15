from pyspark import SparkConf, SparkContext
from pyspark.rdd import RDD
from pyspark import StorageLevel
import random
import json, time
import os, shutil
import argparse

class GraphNode:
    def __init__(self, node_id: int, neighbors: list = None, color: int = -1):
        self.node_id = node_id
        self.neighbors = neighbors if neighbors is not None else []
        self.color = color
        
    def to_dict(self):
        return {"node_id": self.node_id, "neighbors": self.neighbors, "color": self.color}
        
    @classmethod
    def from_dict(cls, data: dict) -> 'GraphNode':
        return cls(node_id=data['node_id'], neighbors=data.get('neighbors', []), color=data.get('color', -1))
        
    def __repr__(self) -> str:
        return f"GraphNode(id={self.node_id}, color={self.color}, neighbors={self.neighbors})"
    
    @staticmethod
    def generate_graph(sc: SparkContext, num_nodes: int, max_degree: int) -> RDD:
        nodes_rdd = sc.parallelize(range(num_nodes), numSlices=sc.defaultParallelism)
        
        def generate_edges(node_id: int):
            rnd = random.Random(node_id)
            neighbors = rnd.sample([n for n in range(num_nodes) if n != node_id],
                                   rnd.randint(1, min(max_degree, num_nodes - 1)))
            return [(node_id, neighbor) for neighbor in neighbors]
        
        edges_rdd = nodes_rdd.flatMap(generate_edges)
        bidirectional = edges_rdd.flatMap(lambda x: [(x[0], x[1]), (x[1], x[0])])
        neighbors_rdd = bidirectional.distinct().combineByKey(
            lambda neighbor: [neighbor],
            lambda acc, neighbor: acc + [neighbor],
            lambda acc1, acc2: acc1 + acc2
        )
        
        graph_rdd = neighbors_rdd.map(lambda x: (x[0], GraphNode(node_id=x[0], neighbors=x[1]))).persist(StorageLevel.MEMORY_AND_DISK)
        return graph_rdd
    
    @staticmethod
    def average_degree(graph_rdd: RDD) -> float:
        total_degree = graph_rdd.map(lambda x: len(x[1].neighbors)).reduce(lambda a, b: a + b)
        num_nodes = graph_rdd.count()
        return total_degree / num_nodes if num_nodes > 0 else 0.0
    

def distributed_coloring(graph_rdd: RDD, max_iterations: int = 100) -> RDD:
    # (node_id, (neighbors, color))
    colored = graph_rdd.mapValues(lambda node: (node.neighbors, -1)).persist(StorageLevel.MEMORY_AND_DISK)

    for i in range(max_iterations):
        # svaki cvor salje svoj ID i boju susjedima
        neighbor_info = colored.map(lambda x: (x[0], x[1][0], x[1][1]))
        neighbor_colors = neighbor_info.flatMap(
            lambda x: [(n, (x[0], x[2])) for n in x[1]]
        ).groupByKey().mapValues(list)

        # bojenje svih cvorova po greedy pravilu
        colored = colored.leftOuterJoin(neighbor_colors).map(
            lambda x: (
                x[0],
                assign_color_with_conflict_check(
                    node_id=x[0],
                    node_data=x[1][0],
                    neighbor_info=x[1][1] if x[1][1] is not None else []
                )
            )
        ).persist(StorageLevel.MEMORY_AND_DISK)

        uncolored = colored.filter(lambda x: x[1][1] == -1).count()
        print(f"Iteration {i+1}: {uncolored} uncolored nodes")
        if uncolored == 0:
            break

    return colored.map(lambda x: (x[0], GraphNode(x[0], x[1][0], x[1][1])))


def assign_color_with_conflict_check(node_id, node_data, neighbor_info):
    neighbors, current_color = node_data
    if current_color != -1:
        return (neighbors, current_color)

    # traze se boje vec obojenih susjeda
    used_colors = {color for _, color in neighbor_info if color != -1}
    color = 0
    while color in used_colors:
        color += 1

    # ako ima konflikt onda najnizi ID se boji
    uncolored_neighbors = [nid for nid, color_val in neighbor_info if color_val == -1]
    if uncolored_neighbors and min(uncolored_neighbors) < node_id:
        return (neighbors, -1)  

    return (neighbors, color)


def validate_coloring(colored_rdd: RDD):
    node_colors = colored_rdd.map(lambda x: (x[0], x[1].color))
    num_uncolored = node_colors.filter(lambda x: x[1] == -1).count()

    conflicts = colored_rdd.flatMap(
        lambda x: [((min(x[0], n), max(x[0], n)), (x[1].color, None)) for n in x[1].neighbors]
    ).reduceByKey(lambda a, b: (a[0], b[0])) \
     .filter(lambda x: x[1][0] is not None and x[1][1] is not None and x[1][0] == x[1][1]) \
     .count()

    num_colors = node_colors.map(lambda x: x[1]).distinct().count()
    return conflicts, num_uncolored, num_colors


#opcije za pokretanje iz komandne linije
def run_with_cli(sc: SparkContext):
    parser = argparse.ArgumentParser(description="Distributed Graph Coloring with Spark")
    parser.add_argument("--input_file", type=str, help="Ulazna datoteka grafa (.json format)")
    parser.add_argument("--num_nodes", type=int, help="Broj čvorova za generisanje grafa")
    parser.add_argument("--max_degree", type=int, help="Maksimalni stepen čvora")
    parser.add_argument("--output_graph", type=str, default="graph_output", help="Izlazni fajl/folder za graf")
    parser.add_argument("--output_coloring", type=str, default="coloring.json", help="Izlazni fajl za rezultat bojenja")
    args = parser.parse_args()

    start_time = time.time()
    if args.input_file:
        with open(args.input_file, "r") as f:
            data = json.load(f)  

        graph_rdd = sc.parallelize(data).map(lambda d: (d["node_id"], GraphNode.from_dict(d)))
    else:
        if args.num_nodes is None or args.max_degree is None:
            raise ValueError("Morate zadati ili --input_file ili (--num_nodes i --max_degree).")
        graph_rdd = GraphNode.generate_graph(sc, args.num_nodes, args.max_degree)

    avg_degree = GraphNode.average_degree(graph_rdd)
    print(f"Average degree: {avg_degree:.2f}")

    colored_rdd = distributed_coloring(graph_rdd).persist()
    conflicts, uncolored, colors_used = validate_coloring(colored_rdd)

    print(f"Total coloring conflicts: {conflicts}")
    print(f"Colors used: {colors_used}")
    print(f"Number of uncolored nodes: {uncolored}")
    print(f"Execution time: {time.time() - start_time:.2f} seconds")

    if os.path.exists(args.output_graph):
        shutil.rmtree(args.output_graph)
    colored_rdd.map(lambda x: json.dumps(x[1].to_dict())).saveAsTextFile(args.output_graph)

    with open(args.output_coloring, "w") as f:
        for node in colored_rdd.collect():
            f.write(json.dumps({"node_id": node[0], "color": node[1].color}) + "\n")


if __name__ == "__main__":
    conf = SparkConf().setAppName("GraphColoring").set("spark.driver.memory", "4g").set("spark.default.parallelism", "10")
    sc = SparkContext(conf=conf)

    import sys
    if len(sys.argv) > 1:
        run_with_cli(sc)
    else:
        num_nodes = 100
        max_degree = 3

        start_time = time.time()
        graph_rdd = GraphNode.generate_graph(sc, num_nodes, max_degree)
        avg_degree = GraphNode.average_degree(graph_rdd)
        print(f"Generated graph with {num_nodes} nodes")
        print(f"Average degree: {avg_degree:.2f}")
        print(f"Graph generation took {time.time() - start_time:.2f} seconds")

        colored_rdd = distributed_coloring(graph_rdd).persist()
        conflicts, uncolored, colors_used = validate_coloring(colored_rdd)
        print(f"Total coloring conflicts: {conflicts}")
        print(f"Colors used: {colors_used}")
        print(f"Number of uncolored nodes: {uncolored}")

        output_path = "graph_output"
        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        colored_rdd.map(lambda x: json.dumps(x[1].to_dict())).saveAsTextFile(output_path)

        print("Sample colored nodes:")
        for node in colored_rdd.take(5):
            print(node)

    sc.stop()
