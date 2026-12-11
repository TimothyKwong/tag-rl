# NOTE: For training RL Agent, change RLSync's Control Model to Training.
# NOTE: In _ready(), Do not change code below 'create and spawn agents'. Otherwise, sync node fails.


extends Node
class_name Game


@export var manager: GameManager
@export var world: GameWorld
@export var character_manager: GameCharacterManager
@export var ui: GameUI
@export var rlsync: Node


func _ready() -> void:	
	# Signal connections with functions
	manager.score_updated.connect(
		ui.set_scoreboard_text
	)
	character_manager.role_updated.connect(
		ui.set_role_text
	)
	
	# Create and spawn agents
	# 0: game_manager.CharacterRole.CHASING
	# 1: game_manager.CharacterRole.RUNNING
	var random_role: int = character_manager.get_random_role()
	var is_player: bool = true
	world.spawn_agents(
		character_manager.player_scene, 
		character_manager.player_count, 
		random_role,
		character_manager.player_color,
		is_player,
		manager.handle_tag_collision
	)
	world.spawn_agents(
		character_manager.enemy_scene, 
		character_manager.enemy_count, 
		1 - random_role,
		character_manager.enemy_color,
		not is_player,
		manager.handle_tag_collision
	)
	# Hold agents until world (map and obstacles) is created
	world.deactivate_agents()
	
	# Set ui on screen
	ui.initialize_ui(
		GlobalConfig.EntityRole.keys()[random_role], 
		character_manager.player_color, 
		character_manager.enemy_color 
	)
	
	# Create floor and obstacles
	world.animate_in_new_obstacles()
	await world.animate_floor_rise()
	
	# Release agents
	world.activate_agents()
	
	# Trigger RLSync node to run after all process have been finished
	rlsync.process_mode = PROCESS_MODE_INHERIT
