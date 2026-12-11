## Manages gameplay loop and round mechanics.

extends Node
class_name GameManager


# Signals
signal score_updated(player_score: int, enemy_score: int)

# Gameplay attributes
enum MatchState { PLAYING, MATCH_OVER, RESETTING }

# State variables
var player_score: int = 0
var enemy_score: int = 0
var current_match_state: MatchState = MatchState.PLAYING

# Exports
## If set to true, the game starts a new round once an agent is tagged. 
## To manually reset the round, set this to false and call [method reset_round].
@export var auto_reset: bool = true
## Duration (in seconds) to freeze frame after agent is tagged.
@export var freeze_frame_duration: float = 0.250

# External references
@export var world: GameWorld
@export var character_manager: GameCharacterManager


## Handles tag collisions between two characters and updates the score.
##
## Validates the match state and roles to ensure a valid tag occurred. 
## Immediately locks the match state to avoid duplicate scoring, calculates 
## the winner, and triggers the post-match sequence.
## If [member auto_reset] is false, you must manually call [method reset_round].
##
## [b]Parameters:[/b]
## [param character_a]: The first [Character] involved in the collision.
## [param character_b]: The second [Character] involved in the collision.
func handle_tag_collision(character_a: Character, character_b: Character) -> void:
	if current_match_state != MatchState.PLAYING:
		return
	
	if character_a.role == character_b.role:
		return
	
	# Lock the game state to safeguard:
	# 1. No double-scoring: update_score() is only called once per round.
	# 2. No continued collisions: Next frames exit immediately via the above guard.
	# 3. Safe to wait: If auto_reset is false, the game idles until reset_round() is called.
	current_match_state = MatchState.MATCH_OVER
	
	_calculate_match_score(character_a, character_b)
	
	await _handle_post_match()


## Evaluates which character won the round based on their roles.
##
## Identifies which character was the chaser during the collision. If the player 
## was chasing, the round is counted as a player victory; otherwise, it is counted 
## as an enemy victory.
##
## [b]Parameters:[/b]
## [param character_a]: One of the colliding characters.
## [param character_b]: The other colliding character.
func _calculate_match_score(character_a: Character, character_b: Character) -> void:
	# Determine if player won or lost
	# If the player was Chasing, touching a Runner means Victory.
	# If the player was Running, getting touched by a Chaser means Defeat.
	var a_is_chasing = character_a.role == GlobalConfig.EntityRole.CHASING
	var chaser = character_a if a_is_chasing else character_b
	var player_won = chaser.controller.is_player()
	update_score(player_won)


## Handles post match transitions before starting a new game. This function 
## 1) deactivates agents using [method deactivate_agents] (freezes the agents in 
## place) and [variable freeze_frame_duration] to produce a "freeze-frame" effect 
## so players can see who tagged whom before the map vanishes and 
## 2) transitions into a new game if [member auto_reset] is true, or leaves the 
## game idling for a manual reset if false.
func _handle_post_match() -> void:
	# Apply a visual freeze/pause for player to verify tag
	world.freeze_agents()
	await get_tree().create_timer(freeze_frame_duration).timeout
	
	# Route game flow based on configuration
	if not auto_reset:
		if OS.is_debug_build():
			print("[GameManager] Collision detected. Auto_reset is set as false, " +
			"so pausing until [method reset_round] is called.")
		return
	
	reset_round(true, false, false, false)


## Adds a point to the winning party's total and broadcasts the change.
##
## [b]Parameters:[/b]
## [param victory]: If [code]true[/code], increments the player's score. 
## If [code]false[/code], increments the enemy's score.
func update_score(victory: bool) -> void:
	if victory:
		player_score += 1
	else:
		enemy_score += 1
	emit_score()


## Resets player and enemy scores by setting scores to 0. 
## Emits new scores via [signal score_updated].
func reset_score() -> void:
	player_score = 0
	enemy_score = 0
	emit_score()


func emit_score() -> void:
	score_updated.emit(player_score, enemy_score)


## An environment reset without animations. 
## [br][br]
##
## [b]Parameters:[/b]
## [param randomize_spawns]: If [code]true[/code], assigns unpredictable spawn coordinates.
## [param swap_map]: If [code]true[/code], clears and replaces the obstacle layout.
## [param swap_role]: If [code]true[/code], triggers a change in character roles.
## [param randomize_role]: If [code]true[/code], 50% chance to flip roles when swapping.
## [br][br]
## 
## [b]Warning:[/b] This method only updates internal game states and world geometry. 
## This method does not call UI animations.
func reset_round(
	randomize_spawns: bool, 
	swap_map: bool, 
	swap_role: bool, 
	swap_lighting: bool,
	randomize_role: bool = true,
) -> void:
	if current_match_state == MatchState.RESETTING:
		return
	
	current_match_state = MatchState.RESETTING
	world.deactivate_agents()
	
	# 0. Lighting change
	if swap_lighting:
		world.animate_new_lighting(NAN, 0.0)
	
	# 1. Obstacle change
	if swap_map:
		world.clear_obstacle_layout()
		world.spawn_obstacle_layout_instant(world.generate_obstacle_layout())
	
	# 2. Role change
	if swap_role and (not randomize_role or randf() < 0.5):
		character_manager.set_new_role()
		character_manager.emit_player_role()
	
	# 3. Respawn agent
	await world.respawn_agents(randomize_spawns)
	await world.settle_agents()
	world.activate_agents()
	
	current_match_state = MatchState.PLAYING
	
	if OS.is_debug_build():
		print("[GameManager] Round has been reset.")
		DebugUtils.print_agents_summary("GameManager", world.active_agents)
