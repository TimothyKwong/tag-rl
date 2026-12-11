## Manages character attributes

extends Node3D
class_name GameCharacterManager


signal role_updated(player_role: String)

@export var world: GameWorld
@export var manager: GameManager

@export_range(0, 1, 1) var player_count: int = 1
@export var player_scene: PackedScene = preload("res://scenes/character.tscn")
@export var player_color: Color = Color("4fd4ffff")

@export_range(0, 2, 1) var enemy_count: int = 1
@export var enemy_scene: PackedScene = preload("res://scenes/character.tscn")
@export var enemy_color: Color = Color("ff6581ff")


## Returns the player agent
func _get_player_agent() -> Character:
	for agent in world.active_agents:
		if is_instance_valid(agent) and agent.controller.is_player():
			return agent
	return null


## Determines the correct role for an agent based on whether a role is forced.
func _get_target_role(agent: Character, forced_role: int) -> int:
	var target_role: int
	
	if forced_role != -1:
		if agent.controller.is_player():
			target_role = forced_role
		else:
			target_role = forced_role ^ 1
	else:
		# If no role is forced (-1), flip current role.
		target_role = agent.role ^ 1
	
	return target_role


## Returns a random role from [enum EntityRole].
func get_random_role() -> int:
	return randi() % 2


## Assigns new gameplay roles to active agents.
##
## Flips the existing roles of all agents by default. If a specific role is 
## forced, it assigns that role to the player and gives the opposite role 
## to the enemy.
##
## [b]Parameters:[/b]
## - [param forced_role]: An [enum EntityRole] integer to force onto the player. 
##
## [b]Note:[/b] Function cannot adjust for pvp or 2pv2ai, created for 1pvai.
func set_new_role(forced_role: int = -1) -> void:
	if forced_role != -1 and forced_role not in GlobalConfig.EntityRole.values():
		push_warning("[CharacterManager] Invalid role received: ", forced_role)
		return
	
	for agent in world.active_agents:
		var target_role := _get_target_role(agent, forced_role)
		agent.set_role(target_role)


## Broadcasts the current player role to all listeners.
func emit_player_role() -> void:
	var player := _get_player_agent()
	var role_string: String = GlobalConfig.EntityRole.find_key(player.role)
	role_updated.emit(role_string)


## Passes player controls to ai, ai will control agent once called.
## Originally used for training RL agent.
func set_ai_vs_ai() -> void:
	for agent in world.active_agents:
		if agent.controller.is_player() and not agent.controller.is_controlled_by_ai():
			agent.controller.let_ai_control()


## Passes ai controls to player, player will control agent once called.
func set_player_vs_ai() -> void:
	for agent in world.active_agents:
		if agent.controller.is_player() and agent.controller.is_controlled_by_ai():
			agent.controller.let_human_control()
