"""
Chat Backup Batch Job: Load existing conversations from Redis into S3.


 
Environment Variables:
  start_date: Optional start date (YYYY-MM-DD). If not set, defaults to yesterday.
  end_date: Optional end date (YYYY-MM-DD). If not set, defaults to yesterday.
"""

import argparse
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime, timedelta
from functools import partial
from multiprocessing import Pool

from src.auth.aws import AWSClass
import src.config.config as config
from src.db.redisHelper import RedisHelper

warnings.filterwarnings('ignore')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_partial_and_get_date_range():
    start_date = os.getenv('start_date')
    end_date = os.getenv('end_date')
    if not start_date and not end_date:
        calc_date = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        return True, calc_date, calc_date
    if (not start_date) != (not end_date):
        raise ValueError('Both start_date and end_date must be provided or both must be None.')
    start_date = datetime.strptime(start_date, '%Y-%m-%d').strftime('%Y-%m-%d')
    end_date = datetime.strptime(end_date, '%Y-%m-%d').strftime('%Y-%m-%d')
    if start_date > end_date:
        raise ValueError('Start date must be less than or equal to end date.')
    return False, start_date, end_date


def backup_conversation_history_to_s3(redis_helper, user_id, chat_type, conversations, s3_backup_directory, partial, s3_client, bucket_name):
    """
    Backup all conversation history for a user from Redis to S3.
    
    Conversations are stored in: ctoassistantconversationalapi/conversation/test/YY/MM/DD/<conversation_id>.json
    
    Args:
        redis_helper: RedisHelper instance
        user_id: User identifier
        chat_type: Type of chat (e.g., 'cto')
        conversations: List of conversation tuples (id, timestamp)
        s3_backup_directory: Base S3 directory path
        partial: Whether this is a partial (daily) or full backup
        s3_client: AWS S3 client
        bucket_name: S3 bucket name
        
    Returns:
        List of S3 file paths that were uploaded
    """
    backup_type = 'partial' if partial else 'full'
    s3_directory = f"{s3_backup_directory}/"
    backup_file_paths = []
    
    for conv in conversations:
        # conv is (conversation_id, score) or a plain id
        if isinstance(conv, (list, tuple)) and len(conv) >= 1:
            conversation_id = conv[0]
            ts = int(conv[1]) if len(conv) > 1 and conv[1] is not None else None
        else:
            conversation_id = conv
            ts = None

        try:
            active_conversation = redis_helper.get_conversation(user_id, conversation_id, chat_type)
        except Exception as e:
            logger.warning(f'Failed to get active conversation for {user_id}:{conversation_id}:{chat_type}: {e}')
            active_conversation = []
        
        try:
            deleted_conversation = redis_helper.get_deleted_conversation(user_id, conversation_id, chat_type)
        except Exception as e:
            logger.warning(f'Failed to get deleted conversation for {user_id}:{conversation_id}:{chat_type}: {e}')
            deleted_conversation = []
        
        try:
            disabled_conversation = redis_helper.get_disabled_conversation(user_id, conversation_id, chat_type)
        except Exception as e:
            logger.warning(f'Failed to get disabled conversation for {user_id}:{conversation_id}:{chat_type}: {e}')
            disabled_conversation = []

        # Get conversation name
        name = None
        try:
            name = redis_helper.get_conversation_name(user_id, conversation_id)
        except Exception as e:
            logger.warning(f'Failed to get conversation name for {user_id}:{conversation_id}: {e}')
            name = conversation_id

        # Determine which conversation state to use
        disabled = False
        if deleted_conversation:
            file_name = f"{conversation_id}-del"
            conversation = deleted_conversation
        elif disabled_conversation:
            file_name = conversation_id
            conversation = disabled_conversation
            disabled = True
        else:
            file_name = conversation_id
            conversation = active_conversation

        # Build the conversation object with Snowflake-compatible structure
        obj = {
            'conversationId': conversation_id,
            'chatType': chat_type,
            'userId': user_id,
            'name': name,
            'timestamp': datetime.utcfromtimestamp(ts).strftime('%Y-%m-%d-%H-%M-%S') if ts else None,
            'content': conversation,
            'disabled': disabled,
            'backupType': backup_type,
            'backedUpAt': datetime.utcnow().isoformat()
        }

        try:
            conversation_json = json.dumps(obj)
            backup_file_path = f"{s3_directory}{file_name}.json"
            logger.info(f'Uploading conversation data to S3 for {user_id}: {backup_file_path}')
            s3_client.put_object(
                Body=conversation_json,
                Bucket=bucket_name,
                Key=backup_file_path,
                ContentType='application/json'
            )
            backup_file_paths.append(backup_file_path)
        except Exception as e:
            logger.error(f'Failed to upload conversation {conversation_id} for user {user_id}: {e}')
            continue

    return backup_file_paths


def backup_and_collect_user_conversations(user_tuple, s3_backup_directory, start_time, end_time, partial, bucket_name, dry_run=False):
    
    user_id, chat_type = user_tuple
    
    try:
        redis_helper = RedisHelper()
        redis_client = redis_helper.get_client()
        
        active_key = f'{user_id}:{chat_type}:active'
        inactive_key = f'{user_id}:{chat_type}:inactive'

        active_conversations = redis_client.zrangebyscore(active_key, start_time, end_time, withscores=True)
        inactive_conversations = redis_client.zrangebyscore(inactive_key, start_time, end_time, withscores=True)

        active = [(c.decode('utf-8') if isinstance(c, bytes) else c, int(s)) for c, s in active_conversations]
        inactive = [(c.decode('utf-8') if isinstance(c, bytes) else c, int(s)) for c, s in inactive_conversations]

        all_conversations = active + inactive

        if not all_conversations:
            logger.debug(f'No conversations found for {user_id}:{chat_type} in time range')
            return []

        if dry_run:
            logger.info(f'[DRY RUN] Would backup {len(all_conversations)} conversations for {user_id}:{chat_type}')
            return [c[0] for c in all_conversations]

        s3_client = AWSClass().get_s3_client()
        bucket = bucket_name or getattr(config, 'bucket_name', None) or 'ratings-repository-test-use'
        
        backup_file_paths = backup_conversation_history_to_s3(
            redis_helper, user_id, chat_type, all_conversations,
            s3_backup_directory, partial, s3_client, bucket
        )
        
        logger.info(f'Backed up {len(backup_file_paths)} conversations for {user_id}:{chat_type}')
        return backup_file_paths
        
    except Exception as e:
        logger.error(f'Failed to backup conversations for {user_id}: {e}', exc_info=True)
        return []


def main():
   
    warnings.filterwarnings('ignore')
    
    try:
        current_date = datetime.now().strftime("%Y/%m/%d")
        s3_backup_directory = f"ctoassistantconversationalapi/conversation/test/{current_date}"
        
        logger.info(f'Starting chat backup job')
        logger.info(f'S3 bucket: ratings-repository-test-use')
        logger.info(f'S3 directory: {s3_backup_directory}')
        
        partial_load, start_date, end_date = check_partial_and_get_date_range()
        logger.info(f'Backup type: {"partial (daily)" if partial_load else "full"}')
        logger.info(f'Date range: {start_date} to {end_date}')
        
        start_time = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp())
        end_time = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp()) + 86400

        redis_helper = RedisHelper()
        redis_client = redis_helper.get_client()
        
        logger.info('Scanning Redis for user conversations...')
        user_keys = [key for key in redis_client.scan_iter(match='*:*:active')]
        
        user_tuples = set()
        for key in user_keys:
            if isinstance(key, bytes):
                key = key.decode('utf-8')
            parts = key.split(':')
            if len(parts) >= 3:
                user_tuples.add((parts[0], parts[1]))

        logger.info(f'Found {len(user_tuples)} unique users across chat types')

        parser = argparse.ArgumentParser(description='Backup chat conversations from Redis to S3')
        parser.add_argument('--bucket', help='S3 bucket name to upload to', required=False)
        parser.add_argument('--prefix', help='S3 key prefix (deprecated, not used)', required=False)
        parser.add_argument('--dry-run', help='Do not upload, just report counts', action='store_true')
        args = parser.parse_args()

        if args.dry_run:
            logger.info('Running in DRY RUN mode - no files will be uploaded')

        max_processes = min(32, (os.cpu_count() or 1) * 2)
        logger.info(f'Using {max_processes} processes for parallel backup')
        
        func = partial(
            backup_and_collect_user_conversations,
            s3_backup_directory=s3_backup_directory,
            start_time=start_time,
            end_time=end_time,
            partial=partial_load,
            bucket_name=args.bucket,
            dry_run=args.dry_run
        )

        results = []
        with Pool(processes=max_processes) as pool:
            results = pool.map(func, list(user_tuples))

        all_paths = [p for sub in results for p in (sub or [])]
        successful_backups = len([p for sub in results for p in (sub or []) if p])
        
        logger.info(f'=====================================')
        logger.info(f'Backup Job Summary:')
        logger.info(f'  Total users processed: {len(user_tuples)}')
        logger.info(f'  Total conversations backed up: {len(all_paths)}')
        logger.info(f'  Backup type: {"partial" if partial_load else "full"}')
        logger.info(f'  S3 bucket: {args.bucket or "ratings-repository-test-use"}')
        logger.info(f'=====================================')
        
        return True
        
    except Exception as e:
        logger.error(f'Chat backup job failed: {e}', exc_info=True)
        return False


if __name__ == '__main__':
    st = time.time()
    try:
        success = main()
        et = time.time()
        elapsed_minutes = (et - st) / 60
        logger.info(f'Chat backup job completed in {elapsed_minutes:.2f} minutes')
        
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        logger.warning('Chat backup job interrupted by user')
        sys.exit(1)
    except Exception as e:
        logger.error(f'Unexpected error in chat backup job: {e}', exc_info=True)
        sys.exit(1)
