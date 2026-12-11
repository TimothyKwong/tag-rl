extends Node

# Control settings
const MOVE_UP: StringName = "move_up"
const MOVE_DOWN: StringName = "move_down"
const MOVE_LEFT: StringName = "move_left"
const MOVE_RIGHT: StringName = "move_right"

# Entity attributes
enum EntityType { 
	PLAYER, 
	ENEMY, 
	OBSTACLE 
}
enum EntityRole { 
	CHASING, # 0
	RUNNING, # 1
	STATIC   # 2
}
