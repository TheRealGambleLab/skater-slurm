import yaml
import pickle
import logging
import numpy as np

from pathlib import Path
from collections import deque

from formats import GeneSimple

from .classes import Task, TaskStream, JobStatusError, EventStatus, GeneStatus
from .watcher import task_loop, status_check, blacklisted_events, write_blacklist

def task_cleanup(cmd:str,config_path:Path) -> None:
	logger = logging.getLogger('__main__')

	with open(config_path,'r') as file:
		config = yaml.safe_load(file)

	# Initialize paths
	main_dir = Path(config['output']['directory'])
	log_dir = main_dir/'slurm'
	temp_dir = main_dir/'temp'
	out_dir = main_dir/'out'
	function_dir = Path(config['files']['function_directory'])

	# Load gene annotations
	with open(temp_dir/'genome.db','rb') as fb: genome:dict[str,GeneSimple] = pickle.load(fb)
	logger.info('Loaded Genome')

	# Allocate event dictionary
	event_dict = blacklisted_events(function_dir,log_dir)

	# Get list of genes
	gene_list = [x for x in genome.keys()]
	gene_dict = {x:GeneStatus(x,log_dir,function_dir,temp_dir,out_dir,event_dict,config['cluster']['num_runs'],config['cluster']['max_runs'],config['files']['optional_events']) for x in gene_list}
	
	# Initialize submission queues
	task_queues = TaskStream(deque(),deque(),deque(),cmd,config_path,log_dir,config['cluster'])

	# Check status of genes
	for gene in gene_dict.values():
		# Check if gene has been loaded
		try:
			event_tasks = gene.check_load()

			# Submit events as needed
			for task in event_tasks:
				event = event_dict[task.name]
				compiled = event.check_compile()
				if not compiled:
					task_queues.compile(task)
		except JobStatusError as err:
			if err.args[0] == 'Job Failed':
				task_queues.load_queue.append(Task('load',gene.name))
			elif err.args[0] == 'Missing Output':
				if len(gene.update_status()) > 0:
					task_queues.load_queue.append(Task('load',gene.name))
			# Move on to next gene
			continue

		# Check runs for submission
		tasks = gene.initialSubmit()
		for task in tasks:
			try:
				tasks.extend(gene.check_run(task.run))
			except JobStatusError:
				task_queues.run(task)

	logger.info('Updated queues')

	try:
		loop_completed = task_loop(task_queues,event_dict,gene_dict,config['cluster']['purge'])
	finally:
		write_blacklist(function_dir,event_dict)
	
	logger.info(status_check(gene_dict,event_dict))

	if loop_completed: logger.info('done')
	else: logger.info('timeout')
