import yaml
import pickle
import logging
import numpy as np
import pandas as pd

from time import sleep
from pathlib import Path
from collections import deque

from loadSkater.genome import unpack_genome

from .classes import Task, TaskStream, JobStatusError, EventStatus, GeneStatus


def read_blacklist(function_dir:Path) -> set[str]:
	# Locate blacklist file
	blacklist_path = function_dir/'blacklist.txt'
	if not blacklist_path.exists(): return set()

	# Read blacklisted events
	with open(blacklist_path) as file:
		return {line.strip() for line in file if len(line.strip()) > 0}

def blacklisted_events(function_dir:Path,log_dir:Path) -> dict[str,EventStatus]:
	event_dict:dict[str,EventStatus] = {}
	for code in read_blacklist(function_dir):
		event = EventStatus(code,log_dir,function_dir,local=False)
		event.failed = True
		event.message = 'blacklisted'
		event_dict[code] = event
	return event_dict

def write_blacklist(function_dir:Path,event_dict:dict[str,EventStatus]) -> None:
	blacklist_path = function_dir/'blacklist.txt'
	function_dir.mkdir(parents=True,exist_ok=True)
	with open(blacklist_path,'w') as file:
		for code in sorted([event.code for event in event_dict.values() if event.failed]):
			file.write(f'{code}\n')

def status_check(gene_dict:dict[str,GeneStatus],event_dict:dict[str,EventStatus]) -> str:
	# Get event status
	event_failed = 0
	event_compiled = 0
	event_pending = 0
	for event in event_dict.values():
		if not event.local: continue
		if event.compiled: event_compiled += 1
		elif event.failed: event_failed += 1
		else: event_pending += 1

	# Get gene status
	gene_failed = 0
	gene_canceled = 0
	gene_diverged = 0
	gene_complete = 0
	gene_pending = 0
	for gene in gene_dict.values():
		if gene.failed: gene_failed += 1
		elif gene.canceled: gene_canceled += 1
		elif gene.diverged: gene_diverged += 1
		elif gene.closed: gene_complete += 1
		else: gene_pending += 1
	status_string =  f"Status:\nEvents:\tfailed: {event_failed}\tcompiled: {event_compiled}\tpending: {event_pending}\nGenes:\tfailed: {gene_failed}\tcanceled: {gene_canceled}\tdiverged: {gene_diverged}\tcompleted: {gene_complete}\tpending: {gene_pending}"
	return status_string

def task_loop(task_queues:TaskStream,event_dict:dict[str,EventStatus],gene_dict:dict[str,GeneStatus],purge:bool=False) -> bool:
	logger = logging.getLogger('__main__')

	# Submit queue to slurm
	task_queues.submit_queue()

	# Loop
	counter = 0
	while task_queues.check_pending() > 0:
		# Check for newly completed jobs
		completed = task_queues.task_status()

		if len(completed) == 0:
			if counter > 16:
				return False
			sleep(min(2**counter,3600))
			task_queues.release_held()
			counter += 1
		else: counter = 0

		# Parse completed tasks
		for x in completed:
			#  Get details of completed tasks
			if x.type == 'compile':
				# Get event
				event = event_dict[x.name]

				if event.check_compile():
					# Event is done
					if event.compiled: logger.info('compiled\t'+event.code)
					else: 
						event.purge()
						logger.info(f'failed\t{event.code}\t{event.message}')

					# Get list of genes dependent on this event
					genes = event.close()
					for gene in genes:
						tasks = gene.initialSubmit()
						for task in tasks:
							task_queues.run(task)
				else:
					# Event needs to be resubmitted
					logger.info(f"recompile\t{x.name}\t{event.message}")
					task_queues.compile(x,immediately=True)

			elif x.type == 'load': # Loading
				# Get GeneStatus object
				gene = gene_dict[x.name]

				# Find slurm file to check output status of run
				try:
					# Get required events
					event_tasks = gene.check_load()
					for task in event_tasks:
						task_queues.compile(task)
					logger.info(f"loaded\t{x.name}")

					# Get compilation tasks
					run_tasks = gene.initialSubmit()
					for task in run_tasks:
						task_queues.run(task)

				except JobStatusError as err:
					logger.info(f"failed\t{x.name}\t{err.args[0]}")
			
			elif x.type == 'run': # Optimizer
				# Get GeneStatus object
				gene = gene_dict[x.name]
				try:
					run_tasks = gene.check_run(x.run)
					logger.info(f"ran\t{gene.name}\t{x.run}")

					if len(run_tasks) != 0:
						# Submit tasks
						for task in run_tasks:
							task_queues.run(task,immediately=True)
					elif gene.closed:
						if purge: gene.purge()
						logger.info(f"closed\t{gene.name}")
					elif gene.diverged:
						if purge: gene.purge()
						logger.info(f"diverged\t{gene.name}")
				except JobStatusError as err:
					if x.attempt < 3:
						logger.info(f"rerun\t{x.name}\t{x.run}\t{err.args[0]}")
						task_queues.run(x,immediately=True)
					else:
						logger.info(f"error\t{x.name}\t{x.run}\t{err.args[0]}")
		# Submit remaining tasks
		task_queues.submit_queue()
	return True

def task_watcher(cmd:str,config_path:Path) -> None:
	# Initialize logger
	logger = logging.getLogger('__main__')

	with open(config_path,'r') as file:
		config:dict = yaml.safe_load(file)

	# Initialize paths
	main_dir = Path(config['output']['directory'])
	main_dir.mkdir(parents=True,exist_ok=True)
	log_dir = main_dir/'slurm'
	log_dir.mkdir(parents=True,exist_ok=True)
	temp_dir = main_dir/'temp'
	temp_dir.mkdir(parents=True,exist_ok=True)
	out_dir = main_dir/'out'
	out_dir.mkdir(parents=True,exist_ok=True)
	function_dir = Path(config['files']['function_directory'])
	function_dir.mkdir(parents=True,exist_ok=True)
	
	# Initialize gene queues
	init_events = ['C0','F0T0C0J0_0','F0F1T0C0J0_0J1_0','F0T0T1C0J0_0J0_1','F0T0F1T1C0J0_0J0_1J1_1']
	event_dict = blacklisted_events(function_dir,log_dir)
	for event_code in init_events:
		event_dict[event_code] = EventStatus(event_code,log_dir,function_dir)

	# Load gene annotations
	df = pd.read_csv(config['files']['annotation'],sep='\t')
	genome = unpack_genome(df)
	
	# Save genome to file
	with open(temp_dir/'genome.db','wb') as fb: pickle.dump(genome,fb)
	logger.info('Parsed Genome')

	# List genes in order of length
	gene_list = [x for x in genome.keys()]
	gene_length = [max(genome[k].txend) - min(genome[k].txstart) for k in gene_list]
	gene_list = [gene_list[i] for i in np.flip(np.argsort(gene_length))]
	gene_dict = {x:GeneStatus(x,log_dir,function_dir,temp_dir,out_dir,event_dict,config['cluster']['num_runs'],config['cluster']['max_runs'],config['files']['optional_events']) for x in gene_list}

	# Initialize submission queues
	task_queues = TaskStream(deque([Task('load',g) for g in gene_list]),deque([e.task for e in event_dict.values() if not e.failed]),deque([]),cmd,config_path,log_dir,config['cluster'])

	try:
		loop_completed = task_loop(task_queues,event_dict,gene_dict,config['cluster']['purge'])
	finally:
		write_blacklist(function_dir,event_dict)
	
	logger.info(status_check(gene_dict,event_dict))

	if loop_completed: logger.info('done')
	else: logger.info('timeout')
