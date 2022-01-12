######################################################################
# This file copyright the Georgia Institute of Technology
#
# Permission is given to students to use or modify this file (only)
# to work on their assignments.
#
# You may NOT publish this file or make it available to others not in
# the course.
#
######################################################################
# Reference:  CS6601 Assignment 2
# Certain methods in this code refer to the CS6601 Search assignment
# Referenced methods: check_explored_states, expand_frontier, get_path_for_item, bidirectional_a_star, get_crossover_states, heuristic,
# get_best_crossover_item
# class PriorityQueue(object)
# ####################################################################

import heapq
import itertools
import math
import copy

from collections import defaultdict

import numpy as np


######################################################################
# Reference:  CS6601 Assignment 2
class PriorityQueue(object):
    """
    A queue structure where each element is served in order of priority.

    Elements in the queue are popped based on the priority with higher priority
    elements being served before lower priority elements.  If two elements have
    the same priority, they will be served in the order they were added to the
    queue.

    Traditionally priority queues are implemented with heaps, but there are any
    number of implementation options.

    (Hint: take a look at the module heapq)

    Attributes:
        queue (list): Nodes added to the priority queue.
    """

    def __init__(self):
        """Initialize a new Priority Queue."""

        self.queue = []
        self.items_dict = {}  # mapping of tasks to entries
        self.REMOVED = '<removed-node>'  # placeholder for a removed task
        self.counter = itertools.count()  # unique sequence count

    def pop(self):
        """
        Pop top priority node from queue.

        Returns:
            The node with the highest priority.
        """
        # while self.queue:
        #     priority, counter, node = heapq.heappop(self.queue)  #
        #     if node is not self.REMOVED:
        #         del self.items_dict[node]  # delete the item from mapping
        #         return node  # Return the item
        # raise KeyError('pop from an empty priority queue')
        # #######print(self.items_dict)
        while self.queue:
            priority, count, node = heapq.heappop(self.queue)
            if node is not self.REMOVED:
                path = node[-1]
                if isinstance(path, list):
                    if (count, path[-1]) in self.items_dict.keys():
                        del self.items_dict[(count, path[-1])]  # Remove the item from dictionary
                else:
                    if node in self.items_dict.keys():
                        del self.items_dict[node]  # Remove the item from dictionary
                return node

    def remove(self, key):
        """
        Remove a node from the queue.

        Hint: You might require this in ucs. However, you may
        choose not to use it or to define your own method.

        Args:
            node (tuple): The node to remove from the queue.
        """
        # ###print("Items in queue dictionary: ", self.items_dict.keys())
        # ###print(self.items_dict.values())
        dictionary_keys = list(self.items_dict.keys())
        for item in dictionary_keys:
            if key == item[1]:
                item = self.items_dict.pop(item)
                item[-1] = self.REMOVED

    def __iter__(self):
        """Queue iterator."""

        return iter(sorted(self.queue))

    def __str__(self):
        """Priority Queue to string."""

        return 'PQ:%s' % self.queue

    def append(self, node):
        """
        Append a node to the queue.

        Args:
            node: Comparable Object to be added to the priority queue.
        """
        #  Update if already present
        # if node[-1] in self.items_dict:
        #     self.remove(node)
        count = next(self.counter)
        priority = node[0]
        item = [priority, count, node]
        path = node[-1]

        # if the second element in the tuple is a list use the last element as key in dictionary
        if isinstance(path, list):
            self.items_dict[(count, path[-1])] = item  # making the last item in the path the key in dictionary
        else:
            self.items_dict[node] = item

        heapq.heappush(self.queue, item)
        # #######print(self.items_dict)

    def __contains__(self, key):
        """
        Containment Check operator for 'in'

        Args:
            key: The key to check for in the queue.

        Returns:
            True if key is found in queue, False otherwise.
        """
        # keys = self.items_dict.keys()
        #
        # for item in keys:
        #     if item[1] == key:
        #         return True
        #
        # return False

        for item in self.items_dict.keys():
            if key == item[1]:
                return True

        return False

        # if key in self.items_dict.keys():
        #     return True
        # else:
        #     return False

        # return key in [n[-1] for n in self.queue]

    def __eq__(self, other):
        """
        Compare this Priority Queue with another Priority Queue.

        Args:
            other (PriorityQueue): Priority Queue to compare against.

        Returns:
            True if the two priority queues are equivalent.
        """

        return self.queue == other.queue

    def size(self):
        """
        Get the current size of the queue.

        Returns:
            Integer of number of items in queue.
        """
        return len(self.queue)

    def is_queue_empty(self):
        # ###print("Items in dictionary at this queue empty point: ", self.items_dict.values())
        # ###print("Items in queue: ", self.queue)
        if not self.items_dict:
            return True
        else:
            return False

    def clear(self):
        """Reset queue to empty (no nodes)."""

        self.queue = []

    def top(self):
        """
        Get the top item in the queue.

        Returns:
            The first item stored in teh queue.
        """

        return self.queue[0]

    def get_item(self, key):

        for item in self.items_dict.keys():
            if key == item[1]:
                priority, count, node = self.items_dict[item]
                return priority, node

    def get_items(self):
        tuple_list = list(self.items_dict.keys())
        first_tuple_elements = [a_tuple[-1] for a_tuple in tuple_list]

        return first_tuple_elements

        return self.items_dict.keys()


######################################################################

class DeliveryPlanner_PartA:
    """
    Required methods in this class are:

      plan_delivery(self, debug = False) which is stubbed out below.
        You may not change the method signature as it will be called directly
        by the autograder but you may modify the internals as needed.

      __init__: which is required to initialize the class.  Starter code is
        provided that intializes class variables based on the definitions in
        testing_suite_partA.py.  You may choose to use this starter code
        or modify and replace it based on your own solution

    The following methods are starter code you may use for part A.
    However, they are not required and can be replaced with your
    own methods.

      _set_initial_state_from(self, warehouse): creates structures based on
          the warehouse and todo definitions and intializes the robot
          location in the warehouse

      _search(self, debug=False): Where the bulk of the A* search algorithm
          could reside.  It should find an optimal path from the robot
          location to a goal.  Hint:  you may want to structure this based
          on whether looking for a box or delivering a box.

    """

    ## Definitions taken from testing_suite_partA.py
    ORTHOGONAL_MOVE_COST = 2
    DIAGONAL_MOVE_COST = 3
    BOX_LIFT_COST = 4
    BOX_DOWN_COST = 2
    ILLEGAL_MOVE_PENALTY = 100

    def __init__(self, warehouse, todo):

        self.todo = todo
        self.boxes_delivered = []
        self.total_cost = 0
        self._set_initial_state_from(warehouse)

        self.delta = [[-1, 0],  # north
                      [0, -1],  # west
                      [1, 0],  # south
                      [0, 1],  # east
                      [-1, -1],  # northwest (diag)
                      [-1, 1],  # northeast (diag)
                      [1, 1],  # southeast (diag)
                      [1, -1]]  # southwest (diag)

        self.delta_directions = ["n", "w", "s", "e", "nw", "ne", "se", "sw"]

        # Can use this for a visual debug
        self.delta_name = ['^', '<', 'v', '>', '\\', '/', '[', ']']

        # Costs for each move
        self.delta_cost = [self.ORTHOGONAL_MOVE_COST,
                           self.ORTHOGONAL_MOVE_COST,
                           self.ORTHOGONAL_MOVE_COST,
                           self.ORTHOGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST]

        self.path_costs = defaultdict(lambda: 0, dict())
        self.sub_path_costs = defaultdict(lambda: 0, dict())
        self.directions = {
            (0, 1): 'w', (0, -1): 'e',
            (1, 0): 'n', (-1, 0): 's',
            (1, -1): 'ne', (-1, 1): 'sw',
            (-1, -1): 'se', (1, 1): 'nw'
        }
        self.grid = copy.deepcopy(self.warehouse_state)

    ## state parsing and initialization function from testing_suite_partA.py
    def _set_initial_state_from(self, warehouse):
        """Set initial state.

        Args:
            warehouse(list(list)): the warehouse map.
        """
        rows = len(warehouse)
        cols = len(warehouse[0])

        self.warehouse_state = [[None for j in range(cols)] for i in range(rows)]
        self.dropzone = None
        self.boxes = dict()

        for i in range(rows):
            for j in range(cols):
                this_square = warehouse[i][j]

                if this_square == '.':
                    self.warehouse_state[i][j] = '.'

                elif this_square == '#':
                    self.warehouse_state[i][j] = '#'

                elif this_square == '@':
                    self.warehouse_state[i][j] = '*'
                    self.dropzone = (i, j)

                else:  # a box
                    box_id = this_square
                    self.warehouse_state[i][j] = box_id
                    self.boxes[box_id] = (i, j)

        self.robot_position = self.dropzone
        self.box_held = None

    ######################################################################
    # Reference:  CS6601 Assignment 2
    def check_explored_states(self, state, explored):
        if state in explored.keys():
            return True
        else:
            return False

    def expand_frontier(self, state_to_be_expanded, path_to_be_expanded, goal, frontier_a, explored_a):
        actions = self.get_neighbors(state_to_be_expanded)
        for each_action in actions:
            # If that node is already explored or if it is in frontier do nothing
            if each_action not in explored_a.keys():
                current_state_path = list(path_to_be_expanded)
                new_state_path = copy.deepcopy(current_state_path)
                # ##print("PC: ", self.get_path_cost_between_nodes(state_to_be_expanded, each_action))
                # ##print("Heu: ", self.heuristic(each_action, goal))
                new_path_cost = self.sub_path_costs[tuple(current_state_path)] + self.get_path_cost_between_nodes(state_to_be_expanded, each_action)[1] + self.heuristic(
                    each_action, goal)
                new_state_path.append(each_action)
                self.sub_path_costs[tuple(new_state_path)] = self.sub_path_costs[tuple(current_state_path)] + \
                                                             self.get_path_cost_between_nodes(state_to_be_expanded, each_action)[1]

                if frontier_a.__contains__(each_action):
                    existing_cost = frontier_a.get_item(each_action)[0]
                    # #######print("Existing cost", existing_cost, " New cost:", new_path_cost)
                    if new_path_cost < existing_cost:
                        # #######print("Replace the existing item in frontier", each_action)
                        frontier_a.remove(each_action)
                        frontier_a.append((new_path_cost, new_state_path))
                else:
                    #  Create a new sequence with the new state added to the path and add it to frontier
                    frontier_a.append((new_path_cost, new_state_path))

    def get_path_for_item(self, crossover_item, path_f, path_b):
        path_f.remove(crossover_item)
        path_b.reverse()
        # #######print(path_f + path_b)
        return path_f + path_b

    def get_crossover_states(self, frontier_a, explored_a, explored_b):
        crossover_set = set(list(frontier_a.get_items()) + list(explored_a.keys()))
        crossover_items = crossover_set.intersection(list(explored_b.keys()))
        return crossover_items

    def heuristic(self, v, goal):
        node_1 = np.array(v)
        node_2 = np.array(goal)
        #
        # ##print("Heuristic: ", v, goal)
        distance = np.linalg.norm(node_1 - node_2)
        # #######print("Euclidean distance:", distance)
        return distance

    def get_best_crossover_item(self, crossover_items, frontier_a, explored_a, explored_b):
        temp_cost = float('inf')
        # ##print("best crossover item", crossover_items, frontier_a, explored_a, explored_b)

        for crossover_item in crossover_items:
            if frontier_a.__contains__(crossover_item):
                path_a = frontier_a.get_item(crossover_item)[1][-1]
            else:
                path_a = copy.deepcopy(explored_a[crossover_item])

            path_b = copy.deepcopy(explored_b[crossover_item])
            path_a_cost = self.sub_path_costs[tuple(path_a)]  # Cost 1
            path_b_cost = self.sub_path_costs[tuple(path_b)]  # Cost 2
            total_cost = path_a_cost + path_b_cost  # total cost of the path

            if total_cost < temp_cost:
                best_cost, item, best_path_a, best_path_b = total_cost, crossover_item, path_a, path_b
                temp_cost = total_cost

        # ######print(item, best_path_a, best_path_b)
        return item, best_path_a, best_path_b

    def bidirectional_a_star(self, start, goal):

        # If start and goal are the same return empty list
        if start == goal:
            return []

        #  Setup initial values
        frontier_start, explored_start = PriorityQueue(), {}
        frontier_goal, explored_goal = PriorityQueue(), {}
        frontier_start.append((0, [start]))
        frontier_goal.append((0, [goal]))

        # Until both the frontiers are not empty
        while not frontier_start.is_queue_empty() or not frontier_goal.is_queue_empty():

            #  Forward search
            if not frontier_start.is_queue_empty():
                (path_cost, path_to_be_expanded) = frontier_start.pop()
                state_to_be_expanded = path_to_be_expanded[-1]
                explored_start[state_to_be_expanded] = path_to_be_expanded

                # ##print(frontier_start)

                if self.check_explored_states(state_to_be_expanded, explored_goal):
                    crossover_items = self.get_crossover_states(frontier_start, explored_start, explored_goal)

                    # #######print("Cross over items :", crossover_items)

                    #  Lets get the best cost path out of cross over items
                    if len(crossover_items) > 0:
                        best_crossover_item, path_f, path_b = self.get_best_crossover_item(crossover_items,
                                                                                           frontier_start, explored_start,
                                                                                           explored_goal)
                        # #######print(best_crossover_item, path_f, path_b)
                        best_path = self.get_path_for_item(best_crossover_item, path_f, path_b)
                        return best_path
                else:
                    #  nodes didn't intersect with the nodes from backward search just expand and add to frontier
                    self.expand_frontier(state_to_be_expanded, path_to_be_expanded, goal, frontier_start, explored_start)

            #  Backward search
            if not frontier_goal.is_queue_empty():

                (path_cost, path_to_be_expanded) = frontier_goal.pop()

                state_to_be_expanded = path_to_be_expanded[-1]
                explored_goal[state_to_be_expanded] = path_to_be_expanded

                if self.check_explored_states(state_to_be_expanded, explored_start):
                    crossover_items = self.get_crossover_states(frontier_goal, explored_goal, explored_start)
                    #  Lets get the best cost path out of cross over items
                    if len(crossover_items) > 0:
                        best_crossover_item, path_b, path_f = self.get_best_crossover_item(crossover_items,
                                                                                           frontier_goal, explored_goal,
                                                                                           explored_start)
                        best_path = self.get_path_for_item(best_crossover_item, path_f, path_b)
                        return best_path
                else:
                    #  nodes didn't intersect with the nodes from backward search just expand and add to frontier
                    self.expand_frontier(state_to_be_expanded, path_to_be_expanded, start, frontier_goal, explored_goal)

        return []

    ######################################################################

    def get_direction_from_path(self, path):

        path_directions = []
        for i in range(len(path) - 1):
            # ##print(path[i], path[i+1])
            diffx, diffy = path[i][0] - path[i + 1][0], path[i][1] - path[i + 1][1]
            # ##print(diffx, diffy)
            path_directions.append(self.directions[(diffx, diffy)])

        return path_directions

    def get_path_cost_between_nodes(self, node1, node2):
        return self.path_costs[tuple([node1, node2])]

    def get_neighbors(self, node):
        neighbors = []
        grid = self.grid

        for each_node, direction, cost in zip(self.delta, self.delta_directions, self.delta_cost):
            x, y = node[0] + each_node[0], node[1] + each_node[1]
            # ##print(x, y)
            if 0 <= x < len(grid) and 0 <= y < len(grid[0]):
                # ##print(self.warehouse_state[x][y])
                if grid[x][y] == '.' or grid[x][y] == '*':
                    neighbors.append((x, y))
                    self.path_costs[tuple([node, (x, y)])] = [direction, cost]

        # ##print("neighbors: ", node, neighbors)
        return neighbors

    def _search(self, start, goal, debug=False):
        """
        This method should be based on Udacity Quizes for A*, see Lesson 12, Section 10-12.
        The bulk of the search logic should reside here, should you choose to use this starter code.
        Please condition any #printout on the debug flag provided in the argument.
        You may change this function signature (i.e. add arguments) as
        necessary, except for the debug argument which must remain with a default of False
        """

        path = self.bidirectional_a_star(start, goal)
        return path

    def plan_delivery(self, debug=False):
        """
        plan_delivery() is required and will be called by the autograder directly.
        You may not change the function signature for it.
        Add logic here to find the moves.  You may use the starter code provided above
        in any way you choose, but please condition any #printouts on the debug flag
        """

        # Find the moves - you may add arguments and change this logic but please leave
        # the debug flag in place and condition all #printouts on it.

        # You may wish to break the task into one-way paths, like this:
        #
        #    moves_to_1   = self._search( ..., debug=debug )
        #    moves_from_1 = self._search( ..., debug=debug )
        #    moves_to_2   = self._search( ..., debug=debug )
        #    moves_from_2 = self._search( ..., debug=debug )
        #    moves        = moves_to_1 + moves_from_1 + moves_to_2 + moves_from_2
        #
        # If you use _search(), you may need to modify it to take some
        # additional arguments for starting location, goal location, and
        # whether to pick up or deliver a box.
        moves = []
        # ##print(self.warehouse_state)
        start_position = self.robot_position
        goal_position = self.robot_position
        self.grid = copy.deepcopy(self.warehouse_state)
        for index, each_goal in enumerate(self.todo):
            # ##print("-----------------------------------------")
            # ##print("Goal: ", each_goal, start_position, self.boxes[each_goal])
            path_to_box = self._search(start_position, self.boxes[each_goal], debug=debug)
            path_to_box_d = self.get_direction_from_path(path_to_box)

            # ##print("path_to_box: ",each_goal,  path_to_box, path_to_box_d)

            for i in range(len(path_to_box_d) - 1):
                moves.append('move ' + path_to_box_d[i])

            moves.append('lift ' + each_goal)
            # Clear box from grid
            self.grid[self.boxes[each_goal][0]][self.boxes[each_goal][1]] = '.'

            # ##print("Path to box: ", path_to_box)
            # ##print(moves)

            if len(path_to_box) >= 2:
                # goal_position = path_to_box[1]
                # ##print("going back :", path_to_box[-2], goal_position)
                path_to_drop_zone = self._search(path_to_box[-2], goal_position, debug=debug)
                path_to_drop_zone_d = self.get_direction_from_path(path_to_drop_zone)
                for i in range(len(path_to_drop_zone_d) - 1):
                    moves.append('move ' + path_to_drop_zone_d[i])

            # d = self.get_direction_from_path([path_to_box[1], self.robot_position])
            # moves.append('down ' + d[0])
            if len(path_to_drop_zone) >= 1:
                moves.append('down ' + path_to_drop_zone_d[-1])
                # ##print(path_to_drop_zone[-1], self.robot_position)
                # moves.append('down ' + self.get_direction_from_path([path_to_drop_zone[-1], self.robot_position])[0])
                # start_position = path_to_drop_zone[-1]
            else:
                # ##print("path to dropzone length less than 1", len(path_to_drop_zone))
                # in this case lets find the path to next goal
                if index + 1 < len(self.todo):
                    ###print("FIndin path between ", path_to_box[0], self.boxes[self.todo[index+1]])
                    new_path = self._search(path_to_box[0], self.boxes[self.todo[index + 1]])
                    ###print("path found ", new_path)
                    if len(new_path) >= 3:
                        moves.append('move ' + self.get_direction_from_path([path_to_box[0], new_path[1]])[0])
                        moves.append('down ' + self.get_direction_from_path([new_path[1], path_to_box[0]])[0])
                        start_position = new_path[1]
                    else:
                        neighbors = self.get_neighbors(path_to_box[0])
                        if len(neighbors) == 1:
                            moves.append('move ' + self.get_direction_from_path([path_to_box[0], neighbors[0]])[0])
                            moves.append('down ' + self.get_direction_from_path([neighbors[0], path_to_box[0]])[0])
                            start_position = neighbors[0]

            if len(path_to_drop_zone) >= 2:
                start_position = path_to_drop_zone[-2]
            # else:
            #     ###print("length of path: ", len(path_to_drop_zone))

            # ##print("path_to_drop_zone: ", each_goal, path_to_drop_zone, path_to_drop_zone_d)
            # ##print(moves)
        # if debug:
        #     for i in range( len(moves) ):
        #         #print(moves[i])

        # ##print(moves)
        # ###print("-----------------------------------------")
        return moves


class DeliveryPlanner_PartB:
    """
    Required methods in this class are:

        plan_delivery(self, debug = False) which is stubbed out below.
        You may not change the method signature as it will be called directly
        by the autograder but you may modify the internals as needed.

        __init__: required to initialize the class.  Starter code is
        provided that intializes class variables based on the definitions in
        testing_suite_partB.py.  You may choose to use this starter code
        or modify and replace it based on your own solution

    The following methods are starter code you may use for part B.
    However, they are not required and can be replaced with your
    own methods.

        _set_initial_state_from(self, warehouse): creates structures based on
            the warehouse and todo definitions and intializes the robot
            location in the warehouse

        _find_policy(self, debug=False): Where the bulk of the dynamic
            programming (DP) search algorithm could reside.  It should find
            an optimal path from the robot location to a goal.
            Hint:  you may want to structure this based
            on whether looking for a box or delivering a box.

    """

    # Definitions taken from testing_suite_partA.py
    ORTHOGONAL_MOVE_COST = 2
    DIAGONAL_MOVE_COST = 3
    BOX_LIFT_COST = 4
    BOX_DOWN_COST = 2
    ILLEGAL_MOVE_PENALTY = 100

    def __init__(self, warehouse, warehouse_cost, todo):

        self.todo = todo
        self.boxes_delivered = []
        self.total_cost = 0
        self._set_initial_state_from(warehouse)
        self.warehouse_cost = warehouse_cost
        self.warehouse = warehouse

        self.delta = [[-1, 0],  # go up
                      [0, -1],  # go left
                      [1, 0],  # go down
                      [0, 1],  # go right
                      [-1, -1],  # up left (diag)
                      [-1, 1],  # up right (diag)
                      [1, 1],  # dn right (diag)
                      [1, -1]]  # dn left (diag)

        self.delta_directions = ["n", "w", "s", "e", "nw", "ne", "se", "sw"]

        # Use this for a visual debug
        self.delta_name = ['^', '<', 'v', '>', '\\', '/', '[', ']']

        # Costs for each move
        self.delta_cost = [self.ORTHOGONAL_MOVE_COST,
                           self.ORTHOGONAL_MOVE_COST,
                           self.ORTHOGONAL_MOVE_COST,
                           self.ORTHOGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST,
                           self.DIAGONAL_MOVE_COST]

        self.path_costs = defaultdict(lambda: 0, dict())
        self.sub_path_costs = defaultdict(lambda: 0, dict())
        self.directions = {
            (0, 1): 'w', (0, -1): 'e',
            (1, 0): 'n', (-1, 0): 's',
            (1, -1): 'ne', (-1, 1): 'sw',
            (-1, -1): 'se', (1, 1): 'nw'
        }
        self.grid = copy.deepcopy(self.warehouse_state)

    # state parsing and initialization function from testing_suite_partA.py
    def _set_initial_state_from(self, warehouse):
        """Set initial state.

        Args:
            warehouse(list(list)): the warehouse map.
        """
        rows = len(warehouse)
        cols = len(warehouse[0])

        self.warehouse_state = [[None for j in range(cols)] for i in range(rows)]
        self.dropzone = None
        self.boxes = dict()

        for i in range(rows):
            for j in range(cols):
                this_square = warehouse[i][j]

                if this_square == '.':
                    self.warehouse_state[i][j] = '.'

                elif this_square == '#':
                    self.warehouse_state[i][j] = '#'

                elif this_square == '@':
                    self.warehouse_state[i][j] = '*'
                    self.dropzone = (i, j)

                else:  # a box
                    box_id = this_square
                    self.warehouse_state[i][j] = box_id
                    self.boxes[box_id] = (i, j)

    ######################################################################
    # Reference:  CS6601 Assignment 2
    def check_explored_states(self, state, explored):
        if state in explored.keys():
            return True
        else:
            return False

    def expand_frontier(self, state_to_be_expanded, path_to_be_expanded, goal, frontier_a, explored_a):
        actions = self.get_neighbors(state_to_be_expanded)
        ##print("actions")
        for each_action in actions:
            ##print("actions2")
            # If that node is already explored or if it is in frontier do nothing
            if each_action not in explored_a.keys():
                current_state_path = list(path_to_be_expanded)
                new_state_path = copy.deepcopy(current_state_path)
                ##print("gdfghjhj")
                ##print("PC: ", self.get_path_cost_between_nodes(state_to_be_expanded, each_action))
                # ##print("Heu: ", self.heuristic(each_action, goal))
                new_path_cost = self.sub_path_costs[tuple(current_state_path)] + self.get_path_cost_between_nodes(state_to_be_expanded, each_action)[1]
                new_state_path.append(each_action)
                self.sub_path_costs[tuple(new_state_path)] = self.sub_path_costs[tuple(current_state_path)] + \
                                                             self.get_path_cost_between_nodes(state_to_be_expanded, each_action)[1]

                if frontier_a.__contains__(each_action):
                    existing_cost = frontier_a.get_item(each_action)[0]
                    ##print("Existing cost", existing_cost, " New cost:", new_path_cost)
                    if new_path_cost < existing_cost:
                        ##print("Replace the existing item in frontier", each_action)
                        frontier_a.remove(each_action)
                        frontier_a.append((new_path_cost, new_state_path))
                else:
                    #  Create a new sequence with the new state added to the path and add it to frontier
                    frontier_a.append((new_path_cost, new_state_path))

        ##print("--- end")

    def get_path_for_item(self, crossover_item, path_f, path_b):
        path_f.remove(crossover_item)
        path_b.reverse()
        # print("path ",path_f, path_b, path_f + path_b)

        if len(path_f) > 0 and len(path_b) > 0:
            if path_f[-1][0] - path_b[0][0] < -1:
                # print("bad path")
                path_b.reverse()

        return path_f + path_b

    def get_crossover_states(self, frontier_a, explored_a, explored_b):
        crossover_set = set(list(frontier_a.get_items()) + list(explored_a.keys()))
        crossover_items = crossover_set.intersection(list(explored_b.keys()))
        return crossover_items

    def heuristic(self, v, goal):
        node_1 = np.array(v)
        node_2 = np.array(goal)
        #
        # ##print("Heuristic: ", v, goal)
        distance = np.linalg.norm(node_1 - node_2)
        # #######print("Euclidean distance:", distance)
        return distance

    def get_best_crossover_item(self, crossover_items, frontier_a, explored_a, explored_b):
        temp_cost = float('inf')
        # ##print("best crossover item", crossover_items, frontier_a, explored_a, explored_b)

        for crossover_item in crossover_items:
            if frontier_a.__contains__(crossover_item):
                path_a = frontier_a.get_item(crossover_item)[1][-1]
            else:
                path_a = copy.deepcopy(explored_a[crossover_item])

            path_b = copy.deepcopy(explored_b[crossover_item])
            path_a_cost = self.sub_path_costs[tuple(path_a)]  # Cost 1
            path_b_cost = self.sub_path_costs[tuple(path_b)]  # Cost 2
            total_cost = path_a_cost + path_b_cost  # total cost of the path

            if total_cost < temp_cost:
                best_cost, item, best_path_a, best_path_b = total_cost, crossover_item, path_a, path_b
                temp_cost = total_cost

        # ######print(item, best_path_a, best_path_b)
        return item, best_path_a, best_path_b

    def bidirectional_a_star(self, start, goal, frontier_goal, explored_goal):

        # If start and goal are the same return empty list,
        if start == goal:
            return [], frontier_goal, explored_goal
        # #print("search: ", start, goal)
        #  Setup initial values
        frontier_start, explored_start = PriorityQueue(), {}
        # frontier_goal, explored_goal = PriorityQueue(), {}
        frontier_start.append((0, [start]))
        # frontier_goal.append((0, [goal]))

        ##print("test", start, goal, frontier_goal, explored_goal)
        # Until both the frontiers are not empty
        while not frontier_start.is_queue_empty() or not frontier_goal.is_queue_empty() and not frontier_goal.size() == 0 and not frontier_start.size() == 0:

            #  Forward search
            if not frontier_start.is_queue_empty() and not frontier_start.size() == 0:
                (path_cost, path_to_be_expanded) = frontier_start.pop()
                state_to_be_expanded = path_to_be_expanded[-1]
                explored_start[state_to_be_expanded] = path_to_be_expanded

                ##print("t1", frontier_start)

                if self.check_explored_states(state_to_be_expanded, explored_goal):
                    crossover_items = self.get_crossover_states(frontier_start, explored_start, explored_goal)

                    ##print("Cross over items :", crossover_items)

                    #  Lets get the best cost path out of cross over items
                    if len(crossover_items) > 0:
                        best_crossover_item, path_f, path_b = self.get_best_crossover_item(crossover_items,
                                                                                           frontier_start, explored_start,
                                                                                           explored_goal)
                        # print(best_crossover_item, path_f, path_b)
                        best_path = self.get_path_for_item(best_crossover_item, path_f, path_b)
                        # #print("ret ", best_path, frontier_goal, explored_goal)
                        return best_path, frontier_goal, explored_goal
                else:
                    #  nodes didn't intersect with the nodes from backward search just expand and add to frontier
                    self.expand_frontier(state_to_be_expanded, path_to_be_expanded, goal, frontier_start, explored_start)

            #  Backward search
            ##print("backward search")
            if not frontier_goal.is_queue_empty() and not frontier_goal.size() == 0:
                ##print(frontier_goal)
                (path_cost, path_to_be_expanded) = frontier_goal.pop()

                state_to_be_expanded = path_to_be_expanded[-1]
                explored_goal[state_to_be_expanded] = path_to_be_expanded

                if self.check_explored_states(state_to_be_expanded, explored_start):
                    crossover_items = self.get_crossover_states(frontier_goal, explored_goal, explored_start)
                    ##print("if2")
                    #  Lets get the best cost path out of cross over items
                    if len(crossover_items) > 0:
                        best_crossover_item, path_b, path_f = self.get_best_crossover_item(crossover_items,
                                                                                           frontier_goal, explored_goal,
                                                                                           explored_start)
                        ##print("if3")
                        best_path = self.get_path_for_item(best_crossover_item, path_f, path_b)
                        ##print("best path ", best_path, frontier_goal, explored_goal)
                        return best_path, frontier_goal, explored_goal
                else:
                    #  nodes didn't intersect with the nodes from backward search just expand and add to frontier
                    ##print("esle")
                    self.expand_frontier(state_to_be_expanded, path_to_be_expanded, start, frontier_goal, explored_goal)

        return [], frontier_goal, explored_goal

    ######################################################################

    def get_direction_from_path(self, path):

        path_directions = []
        for i in range(len(path) - 1):
            # print(path[i], path[i+1])
            diffx, diffy = path[i][0] - path[i + 1][0], path[i][1] - path[i + 1][1]
            # print("Diff " , diffx, diffy)
            if -1 <= diffx <= 1 and -1 <= diffy <= 1:
                path_directions.append(self.directions[(diffx, diffy)])
            # else:
            # print("diff greater ", diffx, diffy)

        return path_directions

    def get_path_cost_between_nodes(self, node1, node2):
        return self.path_costs[tuple([node1, node2])]

    def get_neighbors(self, node):
        neighbors = []
        grid = self.grid
        grid_costs = self.warehouse_cost

        for each_node, direction, cost in zip(self.delta, self.delta_directions, self.delta_cost):
            x, y = node[0] + each_node[0], node[1] + each_node[1]

            if 0 <= x < len(grid) and 0 <= y < len(grid[0]):
                # ##print(self.warehouse_state[x][y])

                if grid[x][y] == '.' or grid[x][y] == '*' or grid[x][y] == '1':
                    neighbors.append((x, y))
                    self.path_costs[tuple([node, (x, y)])] = [direction, cost + grid_costs[x][y]]
                    # ##print("-----------Node---------", node)
                    # ##print((x, y), direction, cost+grid_costs[x][y])

        ##print("neighbors: ", node, neighbors, self.path_costs)
        return neighbors

    def _find_policy(self, goal, pickup_box=True, debug=False):
        """
        This method should be based on Udacity Quizes for Dynamic Progamming,
        see Lesson 12, Section 14-20 and Problem Set 4, Question 5.  The bulk of
        the logic for finding the policy should reside here should you choose to
        use this starter code.  Please condition any #printout on the debug flag
        provided in the argument. You may change this function signature
        (i.e. add arguments) as necessary, except for the debug argument which
        must remain with a default of False
        """

        ##############################################################################
        # insert code in this method if using the starter code we've provided
        ##############################################################################

        # get a shortcut variable for the warehouse (note this is just a view it does not make a copy)
        grid = self.warehouse_state
        grid_costs = self.warehouse_cost
        # print(grid)
        # print(grid_costs)
        final_policy = [[-1 for y in range(len(self.warehouse_state[0]))] for x in range(len(self.warehouse_state))]
        self.paths = dict()
        frontier_goal, explored_goal = PriorityQueue(), {}
        frontier_goal.append((0, [goal]))

        # ##print(final_policy)
        # You will need to fill in the algorithm here to find the policy
        # The following are what your algorithm should return for test case 1
        if pickup_box:
            # To box policy
            # policy = [['B',  'lift 1','move w'],
            #           ['lift 1', '-1', 'move nw'],
            #           ['move n', 'move nw', 'move n']]
            final_policy[goal[0]][goal[1]] = 'B'
            neighbors_goal = self.get_neighbors(goal)
            for x in range(len(grid)):
                for y in range(len(grid[0])):
                    moves = []
                    if grid[x][y] == '.' or grid[x][y] == '*':
                        # ##print(x, y, goal)
                        if (x, y) in neighbors_goal:
                            moves.append('lift ' + self.todo[0])
                        else:
                            # # Get neighbors , get the cheap neighbor, if that neighbor is already in final policy just get direction to that neighbor, otherwise
                            # # do a*
                            ##print("bidirectional " , x, y, goal)
                            path_to_box, frontier_goal, explored_goal = self.bidirectional_a_star((x, y), goal, frontier_goal, explored_goal)
                            ##print(path_to_box, frontier_goal)
                            if len(path_to_box) > 0:
                                path_to_box_d = self.get_direction_from_path(path_to_box)
                                ##print("path_to_box: ",  path_to_box)
                                # for i in range(len(path_to_box_d) - 1):
                                #     moves.append('move ' + path_to_box_d[i])
                                moves.append('move ' + self.get_direction_from_path([path_to_box[0], path_to_box[1]])[0])

                        ##print("------- ", (x, y), grid[x][y], moves)
                        final_policy[x][y] = moves[0]

            print("Final policy: ", final_policy)
        else:
            # Deliver policy
            # policy = [['move e', 'move se', 'move s'],
            #           ['move ne', '-1', 'down s'],
            #           ['move e', 'down e', 'move n']]
            ##print("Delivery policy ")
            neighbors_goal = self.get_neighbors(goal)
            # print("neighbors of goal: ", neighbors_goal)
            for x in range(len(grid)):
                for y in range(len(grid[0])):
                    moves = []
                    if grid[x][y] == '.' or grid[x][y] == '1':
                        # print(1, x, y, goal)
                        if (x, y) in neighbors_goal:
                            # print("x,y neighbor")
                            d = self.get_direction_from_path([(x, y), goal])[0]
                            moves.append('down ' + d)
                        else:
                            # print("not a neighbor")
                            ##print("1 ", (x, y), goal, frontier_goal, explored_goal)
                            if (x, y) == (3, 0):
                                path_to_box, frontier_goal, explored_goal = self.bidirectional_a_star((x, y), goal, frontier_goal, explored_goal)

                            path_to_box, frontier_goal, explored_goal = self.bidirectional_a_star((x, y), goal, frontier_goal, explored_goal)
                            # print("path: ", path_to_box)
                            if len(path_to_box) > 0:
                                path_to_box_d = self.get_direction_from_path(path_to_box)
                                # ##print("path_to_box: ",each_goal,  path_to_box, path_to_box_d)
                                for i in range(len(path_to_box_d) - 1):
                                    moves.append('move ' + path_to_box_d[i])

                        # ##print("------- ", (x, y), grid[x][y], moves)
                        if len(moves) > 0:
                            final_policy[x][y] = moves[0]
                        # else:
                        # print("No moves found for ", (x,y), neighbors_goal, grid[x][y])
                    elif final_policy[x][y] == -1 and grid[x][y] == '*':
                        # print(2, x,y)
                        neighbors = self.get_neighbors((x, y))
                        cheap_neighbor = (x, y)
                        best_cost = 9999
                        for neighbor in neighbors:
                            if best_cost > self.path_costs[tuple([(x, y), neighbor])][1]:
                                best_cost = self.path_costs[tuple([(x, y), neighbor])][1]
                                cheap_neighbor = neighbor
                        d = self.get_direction_from_path([(x, y), cheap_neighbor])[0]
                        # ##print(neighbors, cheap_neighbor)
                        final_policy[x][y] = 'move ' + d
                    # else:
                    #     ##print("3", (x, y), grid[x][y])

            print("Final policy: ", final_policy)

        return final_policy

    def plan_delivery(self, debug=False):
        """
        plan_delivery() is required and will be called by the autograder directly.
        You may not change the function signature for it.
        Add logic here to find the policies:  First to the box from any grid position
        then to the dropzone, again from any grid position.  You may use the starter
        code provided above in any way you choose, but please condition any #printouts
        on the debug flag
        """
        ###########################################################################
        # Following is an example of how one could structure the solution using
        # the starter code we've provided.
        ###########################################################################

        # Start by finding a policy to direct the robot to the box from any grid position
        # The last command(s) in this policy will be 'lift 1' (i.e. lift box 1)
        goal = self.boxes['1']
        to_box_policy = self._find_policy(goal, pickup_box=True, debug=debug)

        # Now that the robot has the box, transition to the deliver policy.  The
        # last command(s) in this policy will be 'down x' where x = the appropriate
        # direction to set the box into the dropzone
        goal = self.dropzone
        deliver_policy = self._find_policy(goal, pickup_box=False, debug=debug)

        # if debug:
        ##print("\nTo Box Policy:")
        # for i in range(len(to_box_policy)):
        # print(to_box_policy[i])

        ##print("\nDeliver Policy:")
        # for i in range(len(deliver_policy)):
        # print(deliver_policy[i])

        ##print("\n\n")

        return (to_box_policy, deliver_policy)


def who_am_i():
    # Please specify your GT login ID in the whoami variable (ex: jsmith123).
    whoami = 'vgandham3'
    return whoami


if __name__ == "__main__":
    """ 
    You may execute this file to develop and test the search algorithm prior to running 
    the delivery planner in the testing suite.  Copy any test cases from the
    testing suite or make up your own.
    Run command:  python warehouse.py
    """

    # Test code in here will not be called by the autograder

    # Testing for Part A
    # testcase 1
    warehouse = ['1#2',
                 '.#.',
                 '..@']

    todo = ['1', '2']

    partA = DeliveryPlanner_PartA(warehouse, todo)
    partA.plan_delivery(debug=True)

    # Testing for Part B
    # testcase 1
    warehouse = ['1..',
                 '.#.',
                 '..@']

    warehouse_cost = [[0, 5, 2],
                      [10, math.inf, 2],
                      [2, 10, 2]]

    todo = ['1']

    partB = DeliveryPlanner_PartB(warehouse, warehouse_cost, todo)
    partB.plan_delivery(debug=True)





