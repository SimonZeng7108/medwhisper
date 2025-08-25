#!/usr/bin/env python3
"""
Conversation Summarizer using Qwen3-0.6B
Summarizes generated conversations from ASR+Diarization results using Qwen3-0.6B model.
"""

import json
import os
import glob
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import logging

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available. Install with: pip install transformers torch")

class ConversationSummarizer:
    """Summarize conversations using Qwen3-0.6B model."""
    
    def __init__(self, model_name="Qwen/Qwen3-0.6B", enable_thinking=False):
        """
        Initialize the conversation summarizer.
        
        Args:
            model_name (str): Hugging Face model name
            enable_thinking (bool): Enable thinking mode for complex conversations
        """
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.model = None
        self.tokenizer = None
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        if TRANSFORMERS_AVAILABLE:
            self._load_model()
        else:
            self.logger.error("Transformers library not available!")
    
    def _load_model(self):
        """Load Qwen3-0.6B model and tokenizer using official HuggingFace template."""
        try:
            self.logger.info(f"🔥 Loading {self.model_name}...")
            
            # Load the tokenizer and the model (following HuggingFace template)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype="auto",
                device_map="auto"
            )
            
            self.logger.info("✅ Model loaded successfully!")
            
        except Exception as e:
            self.logger.error(f"✗ Error loading model: {e}")
            self.model = None
            self.tokenizer = None
    
    def extract_conversation_text(self, conversation_data: Dict[str, Any]) -> str:
        """
        Extract conversation text from diarization results.
        
        Args:
            conversation_data (dict): Conversation data with speakers and segments
            
        Returns:
            str: Formatted conversation text
        """
        if not conversation_data.get('segments'):
            return ""
        
        conversation_lines = []
        
        # Add speakers info
        speakers = conversation_data.get('speakers', [])
        if len(speakers) > 1:
            conversation_lines.append("=== CONVERSATION PARTICIPANTS ===")
            for speaker in speakers:
                conversation_lines.append(f"{speaker['id']}: {speaker.get('description', 'Unknown speaker')}")
            conversation_lines.append("")
        
        # Add conversation segments
        conversation_lines.append("=== CONVERSATION ===")
        for segment in conversation_data['segments']:
            speaker = segment.get('speaker', 'UNKNOWN')
            text = segment.get('text', '').strip()
            start_time = segment.get('start', 0)
            
            if text:
                conversation_lines.append(f"[{start_time:.1f}s] {speaker}: {text}")
        
        return "\n".join(conversation_lines)
    
    def generate_summary(self, conversation_text: str) -> str:
        """
        Generate summary using Qwen3-0.6B following official HuggingFace template.
        
        Args:
            conversation_text (str): The conversation text to summarize
            
        Returns:
            str: Generated summary
        """
        if not self.model or not self.tokenizer:
            return "Error: Model not loaded"
        
        if not conversation_text.strip():
            return "Error: No conversation text provided"
        
        try:
            # Prepare the model input (following HuggingFace template) - Chinese output with detailed analysis
            prompt = f"""请对以下对话进行详细的中文总结分析。请保留所有重要信息和关键词，并按以下结构进行总结：

**核心要求：**
- 保留所有重要的医疗术语、症状描述、药物名称
- 提取并保留所有关键词和专业术语
- 不要遗漏任何重要的细节信息
- 保持原文的准确性和完整性

**分析结构：**
1. **主要话题**: 详细描述讨论的核心内容
2. **参与者角色**: 明确标识每个说话者的身份和职责
3. **关键信息**: 
   - 症状描述（具体症状、持续时间、严重程度）
   - 医疗术语和专业词汇
   - 诊断信息和医学判断
   - 治疗建议和药物信息
4. **重要细节**: 所有提到的具体数据、时间、剂量等
5. **决定和建议**: 明确的治疗方案、后续安排、注意事项

对话内容：
{conversation_text}

详细总结："""

            messages = [
                {"role": "user", "content": prompt}
            ]
            
            # Apply chat template (following HuggingFace template)
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking  # Switches between thinking and non-thinking modes
            )
            model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            
            # Conduct text completion (following HuggingFace template)
            self.logger.info("🤖 Generating summary...")
            
            # Use best practices parameters based on thinking mode
            if self.enable_thinking:
                # For thinking mode: Temperature=0.6, TopP=0.95, TopK=20, MinP=0
                # DO NOT use greedy decoding
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=32768,  # Recommended by HuggingFace
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    do_sample=True,  # NO greedy decoding for thinking mode
                )
            else:
                # For non-thinking mode: Temperature=0.7, TopP=0.8, TopK=20, MinP=0
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=32768,  # Recommended by HuggingFace
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    do_sample=True,
                )
            
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
            
            # Parsing thinking content (following HuggingFace template)
            try:
                # rindex finding 151668 (</think>)
                index = len(output_ids) - output_ids[::-1].index(151668)
            except ValueError:
                index = 0

            thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
            content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

            if self.enable_thinking:
                self.logger.info("🧠 Thinking content generated")
                self.logger.info(f"💭 Final content: {content[:100]}{'...' if len(content) > 100 else ''}")
                return content if content else thinking_content
            else:
                return content if content else thinking_content
                
        except Exception as e:
            self.logger.error(f"✗ Error generating summary: {e}")
            return f"Error generating summary: {str(e)}"
    
    def load_conversation_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load conversation data from JSON file.
        
        Args:
            file_path (str): Path to JSON file
            
        Returns:
            list: List of conversation data
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle both single conversation and list of conversations
            if isinstance(data, dict):
                return [data]
            elif isinstance(data, list):
                return data
            else:
                self.logger.error(f"✗ Invalid JSON format in {file_path}")
                return []
                
        except Exception as e:
            self.logger.error(f"✗ Error loading {file_path}: {e}")
            return []
    
    def summarize_conversation_file(self, file_path: str) -> Dict[str, Any]:
        """
        Summarize all conversations in a file.
        
        Args:
            file_path (str): Path to conversation JSON file
            
        Returns:
            dict: Summary results
        """
        conversations = self.load_conversation_file(file_path)
        if not conversations:
            return {"error": f"No conversations found in {file_path}"}
        
        results = {
            "source_file": file_path,
            "timestamp": datetime.now().isoformat(),
            "model_used": self.model_name,
            "thinking_mode": self.enable_thinking,
            "summaries": []
        }
        
        for i, conversation in enumerate(conversations):
            self.logger.info(f"📝 Processing conversation {i+1}/{len(conversations)} from {Path(file_path).name}")
            
            # Extract conversation text
            conv_text = self.extract_conversation_text(conversation)
            
            if not conv_text.strip():
                summary = "No conversation content to summarize"
            else:
                # Generate summary
                summary = self.generate_summary(conv_text)
            
            # Store result
            result = {
                "conversation_index": i,
                "num_speakers": conversation.get('summary', {}).get('num_speakers', 0),
                "duration": conversation.get('metadata', {}).get('duration_seconds', 0),
                "original_confidence": conversation.get('summary', {}).get('confidence', 0),
                "conversation_text": conv_text,
                "summary": summary
            }
            
            results["summaries"].append(result)
        
        return results
    
    def batch_summarize(self, input_pattern="*diarization_results*.json", output_dir="summaries", debug_mode=False):
        """
        Batch summarize all conversation files matching pattern.
        
        Args:
            input_pattern (str): Glob pattern for input files
            output_dir (str): Output directory for summaries
            debug_mode (bool): Enable debug mode for filename format
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Find conversation files
        conversation_files = glob.glob(input_pattern)
        
        if not conversation_files:
            self.logger.warning(f"⚠️ No files found matching pattern: {input_pattern}")
            return
        
        self.logger.info(f"🔍 Found {len(conversation_files)} conversation files")
        
        for file_path in conversation_files:
            try:
                self.logger.info(f"🎯 Summarizing: {file_path}")
                
                # Generate summary
                results = self.summarize_conversation_file(file_path)
                
                # Generate output filename based on memory format: vqa_name_number_date
                if debug_mode:
                    output_filename = "debug.json"  # In debug mode, filename is just 'debug'
                else:
                    # Extract base name and create proper format: vqa_name_number_date
                    base_name = Path(file_path).stem
                    date_str = datetime.now().strftime("%Y%m%d")
                    
                    # Try to extract meaningful parts from filename
                    if "aggressive" in base_name:
                        summary_type = "aggressive"
                    elif "pyannote" in base_name:
                        summary_type = "pyannote"
                    else:
                        summary_type = "conversation"
                    
                    # Format: vqa_name_number_date (following memory format)
                    output_filename = f"vqa_{summary_type}_1_{date_str}.json"
                
                output_path = os.path.join(output_dir, output_filename)
                
                # Save results
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                
                self.logger.info(f"✅ Summary saved to: {output_path}")
                
            except Exception as e:
                self.logger.error(f"✗ Error processing {file_path}: {e}")
        
        self.logger.info("🎉 Batch summarization completed!")


def demo_thinking_vs_non_thinking():
    """Demo showing difference between thinking and non-thinking modes."""
    print("🎯 Qwen3-0.6B Conversation Summarizer Demo")
    print("=" * 50)
    
    # Sample conversation text (Chinese medical conversation with more specific details)
    sample_conversation = """=== 对话参与者 ===
SPEAKER_1: 医生 (神经内科主治医师)
SPEAKER_2: 患者 (35岁女性)

=== 对话内容 ===
[0.0s] SPEAKER_1: 您好，请坐。今天来看什么问题？
[5.2s] SPEAKER_2: 医生您好，我最近两周一直头痛，疼痛指数大概7-8分，严重影响工作和睡眠。
[12.1s] SPEAKER_1: 我了解了。您能具体描述一下疼痛的性质吗？是搏动性疼痛、紧束感还是刺痛？
[18.3s] SPEAKER_2: 主要是搏动性疼痛，位置在双侧颞部，通常早上6-7点开始，下午逐渐加重。
[25.5s] SPEAKER_1: 有伴随症状吗？比如恶心、呕吐、畏光或者视觉异常？
[32.8s] SPEAKER_2: 有轻微恶心，但没有呕吐。对光线比较敏感，看电脑屏幕会加重疼痛。
[40.1s] SPEAKER_1: 您的血压情况如何？最近有测量过吗？
[45.3s] SPEAKER_2: 上周体检血压是140/90mmHg，比以前偏高一些。
[52.7s] SPEAKER_1: 根据您的症状，考虑紧张性头痛合并轻度高血压。建议您先口服布洛芬缓释胶囊200mg，每日两次，连服3天。同时需要监测血压，如持续升高需要启动降压治疗。"""
    
    print("📝 Sample Conversation:")
    print(sample_conversation[:200] + "...\n")
    
    # Test both modes
    for thinking_mode in [False, True]:
        mode_name = "Thinking Mode" if thinking_mode else "Non-Thinking Mode"
        print(f"🧠 Testing {mode_name}")
        print("-" * 30)
        
        summarizer = ConversationSummarizer(enable_thinking=thinking_mode)
        if summarizer.model is None:
            print("❌ Model not loaded. Please install transformers and torch.")
            return
        
        summary = summarizer.generate_summary(sample_conversation)
        print(f"📄 Summary ({mode_name}):")
        print(summary)
        print("\n" + "=" * 50 + "\n")


def main():
    """Main function for command-line usage following HuggingFace best practices."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Summarize conversations using Qwen3-0.6B")
    parser.add_argument("--input-pattern", default="*diarization_results*.json", 
                       help="Glob pattern for input files")
    parser.add_argument("--output-dir", default="summaries", 
                       help="Output directory for summaries")
    parser.add_argument("--enable-thinking", action="store_true", 
                       help="Enable thinking mode for complex reasoning (Temperature=0.6, TopP=0.95)")
    parser.add_argument("--debug", action="store_true", 
                       help="Debug mode (uses 'debug' filename format)")
    parser.add_argument("--single-file", type=str, 
                       help="Summarize a single file instead of batch processing")
    parser.add_argument("--demo", action="store_true", 
                       help="Run demo showing thinking vs non-thinking modes")
    
    args = parser.parse_args()
    
    # Run demo if requested
    if args.demo:
        demo_thinking_vs_non_thinking()
        return
    
    # Initialize summarizer with HuggingFace best practices
    print(f"🔥 Initializing Qwen3-0.6B Summarizer")
    print(f"💭 Thinking mode: {'Enabled' if args.enable_thinking else 'Disabled'}")
    if args.enable_thinking:
        print("   └── Using Temperature=0.6, TopP=0.95, TopK=20 (HF best practices)")
    else:
        print("   └── Using Temperature=0.7, TopP=0.8, TopK=20 (HF best practices)")
    
    summarizer = ConversationSummarizer(enable_thinking=args.enable_thinking)
    
    if args.single_file:
        # Process single file
        results = summarizer.summarize_conversation_file(args.single_file)
        
        # Save result using memory format
        if args.debug:
            output_filename = "debug.json"  # Updated to match memory
        else:
            date_str = datetime.now().strftime("%Y%m%d")
            output_filename = f"vqa_summary_1_{date_str}.json"  # Following memory format
        
        output_path = os.path.join(args.output_dir, output_filename)
        
        os.makedirs(args.output_dir, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Summary saved to: {output_path}")
    else:
        # Batch process
        summarizer.batch_summarize(
            input_pattern=args.input_pattern,
            output_dir=args.output_dir,
            debug_mode=args.debug
        )


if __name__ == "__main__":
    main()
