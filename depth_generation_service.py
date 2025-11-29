# depth_generation_service.py

import os
import logging
import json
import time
import asyncio
from typing import List, Dict, Any, Optional, Union, Tuple
from enum import Enum
import hashlib
import re
import math
from dotenv import load_dotenv

import aiohttp
import tiktoken
import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document as LangChainDocument
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from google import genai
from google.genai import types

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("depth_generation_service")
load_dotenv(override=False)


class LLMProvider(str, Enum):
    """Enum for supported LLM providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"


class LLMModel(str, Enum):
    """Enum for supported LLM models"""
    # OpenAI models
    GPT_4_TURBO = "gpt-4-turbo"
    GPT_4_VISION = "gpt-4-vision-preview"

    # Anthropic models
    CLAUDE_3_OPUS = "claude-3-opus-20240229"
    CLAUDE_3_SONNET = "claude-3-sonnet-20240229"
    CLAUDE_3_HAIKU = "claude-3-haiku-20240307"

    # Google models
    GEMINI_FLASH = "gemini-2.0-flash-001"


class DepthLevel(int, Enum):
    """Enum for document depth levels"""
    HIGH = 1  # Most condensed/abstract
    MEDIUM = 2
    LOW = 3 # Full content


class DocumentSection:
    """Represents a section of a document at a specific depth level"""

    def __init__(
        self,
        content: str,
        depth_level: DepthLevel,
        section_id: str,
        parent_id: Optional[str] = None,
        child_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.content = content
        self.depth_level = depth_level
        self.section_id = section_id
        self.parent_id = parent_id
        self.child_ids = child_ids or []
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            "content": self.content,
            "depth_level": self.depth_level.value,
            "section_id": self.section_id,
            "parent_id": self.parent_id,
            "child_ids": self.child_ids,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DocumentSection':
        """Create from dictionary representation"""
        depth_level = DepthLevel(data["depth_level"])
        return cls(
            content=data["content"],
            depth_level=depth_level,
            section_id=data["section_id"],
            parent_id=data.get("parent_id"),
            child_ids=data.get("child_ids", []),
            metadata=data.get("metadata", {})
        )


class DepthDocument:
    """Represents a full document with multiple depth levels"""

    def __init__(
        self,
        document_id: str,
        title: str,
        author: Optional[str] = None,
        sections: Optional[List[DocumentSection]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.document_id = document_id
        self.title = title
        self.author = author
        self.sections = sections or []
        self.metadata = metadata or {}

    def add_section(self, section: DocumentSection) -> None:
        """Add a section to the document"""
        self.sections.append(section)

    def get_sections_by_depth(self, depth_level: DepthLevel) -> List[DocumentSection]:
        """Get all sections at a specific depth level"""
        return [s for s in self.sections if s.depth_level == depth_level]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            "document_id": self.document_id,
            "title": self.title,
            "author": self.author,
            "sections": [s.to_dict() for s in self.sections],
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DepthDocument':
        """Create from dictionary representation"""
        sections = [DocumentSection.from_dict(
            s) for s in data.get("sections", [])]
        return cls(
            document_id=data["document_id"],
            title=data["title"],
            author=data.get("author"),
            sections=sections,
            metadata=data.get("metadata", {})
        )


class DepthGenerationConfig:
    """Configuration for depth generation"""

    def __init__(
        self,
        num_depth_levels: int = 3,
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        provider: LLMProvider = LLMProvider.OPENAI,
        model: LLMModel = LLMModel.GPT_4_TURBO,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        keywords_per_chunk: int = 10,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        self.num_depth_levels = num_depth_levels
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.keywords_per_chunk = keywords_per_chunk
        self.api_key = api_key or self._get_api_key()
        self.api_base = api_base or self._get_api_base(provider)

        self.client = self._initialize_client()

    def _get_api_key(self) -> str:
        """Retrieve API key from environment variables based on the provider."""
        env_var_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GOOGLE_API_KEY",
        }
        env_var = env_var_map.get(self.provider)
        if not env_var:
            raise ValueError(f"Unsupported provider: {self.provider}")
        api_key = os.getenv(env_var)
        if not api_key:
            raise ValueError(
                f"API key not found for provider {self.provider}. Set the {env_var} environment variable.")
        return api_key

    def _get_api_base(self, provider: LLMProvider) -> str:
        """Get API base URL from environment variables or use default"""
        defaults = {
            LLMProvider.OPENAI: "https://api.openai.com/v1",
            LLMProvider.ANTHROPIC: "https://api.anthropic.com",
            LLMProvider.GOOGLE: "https://generativelanguage.googleapis.com/v1beta"
        }

        env_var_map = {
            LLMProvider.OPENAI: "OPENAI_API_BASE",
            LLMProvider.ANTHROPIC: "ANTHROPIC_API_BASE",
            LLMProvider.GOOGLE: "GOOGLE_API_BASE",
        }

        env_var = env_var_map.get(provider)
        if not env_var:
            return defaults.get(provider, "")

        return os.getenv(env_var, defaults.get(provider, ""))

    def _initialize_client(self):
        """Initialize and return the client for the selected provider."""
        if self.provider == "openai":
            return AsyncOpenAI(api_key=self.api_key)
        elif self.provider == "anthropic":
            return AsyncAnthropic(api_key=self.api_key)
        elif self.provider == "google":
            # The stable API endpoints can be selected by setting the API version to v1.
            return genai.Client(api_key=self.api_key, http_options=types.HttpOptions(api_version='v1'))
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")


class DepthGenerationService:
    """Service for generating multi-layered depth summaries of documents"""

    def __init__(self, config: Optional[DepthGenerationConfig] = None):
        self.config = config or DepthGenerationConfig()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
        )

    async def process_document(
        self,
        documents: List[LangChainDocument],
        title: str,
        author: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> DepthDocument:
        """Process a document to generate multi-layered depth summaries

        Args:
            documents: List of LangChain Document objects containing content and metadata
            title: Document title
            author: Document author (optional)
            metadata: Additional document metadata (optional)

        Returns:
            DepthDocument: A document with multiple depth layers
        """
        try:
            logger.info(f"Processing document: {title}")
            start_time = time.time()

            # Generate a stable document ID by combining content from the first few documents
            content_sample = " ".join(
                [doc.page_content[:100] for doc in documents[:3]])
            document_id = self._generate_document_id(title, content_sample)

            # Initialize the depth document
            depth_doc = DepthDocument(
                document_id=document_id,
                title=title,
                author=author,
                metadata=metadata or {}
            )

            # Calculate the actual lowest (most detailed) depth level based on config
            lowest_depth_level = DepthLevel(self.config.num_depth_levels)
            logger.info(
                f"Lowest depth level for main content: {lowest_depth_level.value}")

            # Add the full content as the lowest depth level (most detailed)
            full_doc_sections = await self._process_full_document(documents, lowest_depth_level)
            for section in full_doc_sections:
                depth_doc.add_section(section)

            logger.info("Length of original document sections: %d",
                        len(full_doc_sections))
            
            # Generate higher depth levels in the correct order (from most detailed to most abstract)
            # The key difference is that each higher level will have fewer sections
            for depth_level_value in reversed(range(1, lowest_depth_level.value)):
                await self._generate_consolidated_depth_level(depth_doc, DepthLevel(depth_level_value))

            processing_time = time.time() - start_time
            logger.info(
                f"Document processing completed in {processing_time:.2f} seconds")

            # Add processing metadata
            depth_doc.metadata.update({
                "processing_time": processing_time,
                "num_depth_levels": self.config.num_depth_levels,
                "llm_provider": self.config.provider.value,
                "llm_model": self.config.model.value,
                "processed_at": time.time()
            })

            return depth_doc

        except Exception as e:
            logger.error(f"Error processing document: {str(e)}", exc_info=True)
            raise

    async def _process_full_document(
        self,
        documents: List[LangChainDocument],
        depth_level: DepthLevel
    ) -> List[DocumentSection]:
        """Process the full document content, splitting it into manageable sections with source tracking"""
        logger.info("Number of documents to process: %d", len(documents))
        sections = []

        # Split the documents into chunks, preserving metadata
        split_docs = self.text_splitter.split_documents(documents)

        logger.info(f"Split document into {len(split_docs)} chunks")

        # Process each chunk
        for i, doc in enumerate(split_docs):
            section_id = f"section_{depth_level.value}_{i}"

            logger.info("Doc metadata: %s", doc.metadata)
            # Extract source metadata
            source_metadata = {
                "position": i,
                "word_count": len(doc.page_content.split()),
                "is_original": True
            }

            # Preserve all original metadata from the document
            source_metadata.update(doc.metadata)

            section = DocumentSection(
                content=doc.page_content,
                depth_level=depth_level,
                section_id=section_id,
                metadata=source_metadata
            )
            sections.append(section)

        logger.info(
            f"Created {len(sections)} document sections at depth level {depth_level.value}")

        return sections

    async def _generate_consolidated_depth_level(self, depth_doc: DepthDocument, target_depth: DepthLevel) -> None:
        """
        Generate a specific depth level by consolidating sections from the level below.
        This creates fewer, broader sections as we move up the hierarchy.
        """
        logger.info(
            f"Generating consolidated depth level {target_depth.value}")

        # Get the sections from the next lower depth level
        source_depth = DepthLevel(target_depth.value + 1)
        source_sections = depth_doc.get_sections_by_depth(source_depth)

        # Skip if no source sections found
        if not source_sections:
            logger.warning(
                f"No source sections found at depth {source_depth.value}")
            return

        # Sort sections by position
        source_sections.sort(key=lambda s: s.metadata.get("position", 0))

        # Calculate how many sections should be in this level
        # The formula creates an exponential reduction in sections as we move up
        # For example: if level 3 has 20 sections, level 2 might have 7, and level 1 might have 2-3
        total_source_sections = len(source_sections)

        # If we're at the highest level (1), we want very few sections (1-3)
        if target_depth.value == 1:
            target_section_count = min(max(1, total_source_sections // 10), 3)
        else:
            # For intermediate levels, reduce by a factor related to the depth
            reduction_factor = 2 + \
                (self.config.num_depth_levels - target_depth.value)
            target_section_count = max(
                1, total_source_sections // reduction_factor)

        logger.info(
            f"Consolidating {total_source_sections} sections into {target_section_count} sections")

        # Group source sections into chunks for consolidation
        section_groups = self._group_sections_for_consolidation(
            source_sections, target_section_count)

        # Process each group to create a consolidated section
        previous_section_content = None
        new_sections = []

        for i, section_group in enumerate(section_groups):
            # Create a consolidated section from this group
            consolidated_section = await self._consolidate_sections(
                section_group,
                target_depth,
                i,
                len(section_groups),
                depth_doc.title,
                previous_section_content
            )

            new_sections.append(consolidated_section)

            # Store the generated content for context in the next iteration
            previous_section_content = consolidated_section.content

        # Add new sections to the document and update references
        for new_section in new_sections:
            depth_doc.add_section(new_section)

            # Update parent-child relationships with all source sections in this group
            for section_id in new_section.metadata.get("source_section_ids", []):
                # Find the source section
                for source_section in source_sections:
                    if source_section.section_id == section_id:
                        # Add child reference to the new section
                        new_section.child_ids.append(source_section.section_id)
                        # Add parent reference to the source section
                        source_section.parent_id = new_section.section_id
                        break

    def _group_sections_for_consolidation(
        self,
        sections: List[DocumentSection],
        target_count: int
    ) -> List[List[DocumentSection]]:
        """
        Group sections into logical chunks for consolidation.
        """
        if target_count >= len(sections):
            # If we want more sections than we have, just return each as its own group
            return [[section] for section in sections]

        if target_count == 1:
            # If we want only one section, return all sections as a single group
            return [sections]

        # Try to identify logical section groups by headings
        section_groups = []
        current_group = []

        # Calculate approximate size of each group
        target_group_size = len(sections) / target_count

        # Distribute sections into groups
        for i, section in enumerate(sections):
            current_group.append(section)

            # Check if we should close this group
            if (len(current_group) >= target_group_size and
                    i < len(sections) - 1) or i == len(sections) - 1:
                section_groups.append(current_group)
                current_group = []

                # If we've created enough groups and have processed all sections, stop
                if len(section_groups) >= target_count:
                    # Add any remaining sections to the last group
                    if i < len(sections) - 1:
                        section_groups[-1].extend(sections[i+1:])
                    break

        return section_groups

    async def _consolidate_sections(
        self,
        sections: List[DocumentSection],
        target_depth: DepthLevel,
        position: int, num_groups: int,
        document_title: str, previous_section_content: Optional[str] = None

    ) -> DocumentSection:
        """
        Consolidate multiple sections into a single higher-level section
        """
        # Collect content and metadata from all source sections
        combined_content = "\n\n".join(section.content for section in sections)

        # Calculate total word count for target size estimation
        total_word_count = sum(len(section.content.split())
                               for section in sections)

        # Target word count will be a fraction of the total, based on depth level
        compression_ratio = self._calculate_compression_ratio(
            target_depth, self.config.num_depth_levels)
        target_word_count = max(int(total_word_count * compression_ratio), 100)

        # Build context information
        context = {
            "document_title": document_title,
            "total_sections": len(sections),
            "depth_level": target_depth.value,
            "total_levels": self.config.num_depth_levels,
            "is_first": position == 0,
            "is_last": position == num_groups - 1,
            "position": position,
            "num_groups": num_groups,
        }

        # Generate consolidated content
        consolidated_content = await self._generate_contextual_content(
            combined_content,
            target_depth,
            target_word_count,
            context,
            previous_section_content
        )

        # Create new section
        new_section_id = f"section_{target_depth.value}_{position}"

        # Create and return the new section
        source_section_ids = [section.section_id for section in sections]
        consolidated_section = DocumentSection(
            content=consolidated_content,
            depth_level=target_depth,
            section_id=new_section_id,
            metadata={
                "position": position,
                "word_count": len(consolidated_content.split()),
                "is_original": False,
                "source_section_ids": source_section_ids,
                "consolidated_from": len(sections)
            }
        )

        return consolidated_section

    def _calculate_compression_ratio(self, depth_level: DepthLevel, num_depth_levels: int) -> float:
        """
        Calculate compression ratio based on depth level and total number of levels.
        Uses a logarithmic scale for more natural-feeling content length differences.
        """
        if depth_level.value == num_depth_levels:
            return 1.0  # No compression for the lowest level (full content)

        # Calculate position in the hierarchy (0 for highest level, 1 for lowest)
        relative_position = (depth_level.value - 1) / (num_depth_levels - 1)

        # Apply logarithmic curve for more natural compression steps
        # This will create larger differences between high levels and smaller differences at lower levels
        if num_depth_levels <= 3:
            # For fewer levels, use a simpler linear scale
            return 0.15 + relative_position * 0.85
        else:
            # For more levels, use a logarithmic scale
            # log10(x+1) gives us a curve that starts at 0 and grows more slowly as x increases
            # We rescale it to our target range (0.1 to 1.0)
            log_factor = math.log10(1 + 9 * relative_position) / math.log10(10)
            return 0.1 + log_factor * 0.9

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((aiohttp.ClientError, TimeoutError)),
        reraise=True
    )
    async def _generate_contextual_content(
        self,
        content: str,
        target_depth: DepthLevel,
        target_word_count: int,
        context: Dict[str, Any],
        previous_section_content: Optional[str] = None
    ) -> str:
        """
        Generate content at the target depth level with enhanced context awareness and cohesion
        """

        # Define the content transformation style based on depth level
        styles = {
            DepthLevel.HIGH: "Create an extremely concise representation that captures only the most essential elements",
            DepthLevel.MEDIUM: "Create a balanced representation that includes key details and supporting information",
            DepthLevel.LOW: "Create a comprehensive representation that preserves most information and context"
        }

        style = styles.get(target_depth, "Create a balanced representation")

        # Construct contextual information about document position
        position_context = ""
        if context["is_first"]:
            position_context = "This is the beginning of the document."
        elif context["is_last"]:
            position_context = "This is the conclusion of the document."
        else:
            position_context = f"This is section {context['position']} of {context['num_groups']}."

        # Add transition context for coherence
        transition_context = ""
        if previous_section_content and not context["is_first"]:
            # Only provide a snippet to avoid token bloat
            prev_snippet = previous_section_content[:300] + "..." if len(
                previous_section_content) > 300 else previous_section_content
            transition_context = f"""
            The previous section covered:
            {prev_snippet}
            
            Ensure your representation smoothly follows from this content.
            """

        # Construct prompts based on provider
        if self.config.provider == LLMProvider.ANTHROPIC:
            prompt = f"""
            <context>
            You are generating a multi-layered representation of a document that allows readers to dynamically adjust the level of detail. This is depth level {target_depth.value}, where level 1 is most abstract and higher numbers increase in detail.
            
            Document title: {context['document_title']}
            {position_context}
            </context>
            
            <instructions>
            {style}. You are creating a consolidated representation of multiple document sections that have been combined. Your output should:
            
            1. Be approximately {target_word_count} words
            2. Create a coherent, unified representation that reads as a single section
            3. Identify and preserve key themes, terminology, concepts, and technical details
            4. Maintain factual accuracy with no fabrication or hallucination
            5. Create an appropriate structure that might differ from the original sections
            6. Present information at the appropriate level of abstraction for depth level {target_depth.value}
            7. Focus on creating value for the reader at this level of abstraction, not just shortening content
            8. Focus on meaningful content such as explanations, arguments, insights, or findings
            9. Omit administrative elements like table of contents, acknowledgments, copyright notices, repetitive headers/footers unless specifically relevant
            10. Include code snippets, data tables, or references only if they directly contribute to understanding the main content
            
            Use Markdown formatting:
            - Code blocks with language specification (```python)
            - Markdown tables for data
            - Appropriate heading levels and formatting
            
            Remember, this is not simply a summary but a representation of the content that provides a different perspective appropriate to this depth level.
            
            Transition guidance: {transition_context}
            The transition context above provides information about how this section connects to previous or subsequent sections. Use this to ensure your representation maintains narrative flow and properly connects to surrounding content. When transition context is provided, incorporate appropriate connective language or contextual framing.
            
            Output only the final representation text with no explanations or meta-commentary.
        
            </instructions>
            
            <text>
            {content}
            </text>
            """
        else:
            # Generic prompt for other providers
            prompt = f"""
            You are generating a multi-layered representation of a document that allows readers to dynamically adjust the level of detail. This is depth level {target_depth.value}, where level 1 is most abstract and higher numbers increase in detail.
            
            Document title: {context['document_title']}
            {position_context}
            
            {style}. You are creating a consolidated representation of multiple document sections that have been combined. Your output should:
            
            1. Be approximately {target_word_count} words
            2. Create a coherent, unified representation that reads as a single section
            3. Identify and preserve key themes, terminology, concepts, and technical details
            4. Maintain factual accuracy with no fabrication or hallucination
            5. Create an appropriate structure that might differ from the original sections
            6. Present information at the appropriate level of abstraction for depth level {target_depth.value}
            7. Focus on creating value for the reader at this level of abstraction, not just shortening content
            8. Focus on meaningful content such as explanations, arguments, insights, or findings
            9. Omit administrative elements like table of contents, acknowledgments, copyright notices, repetitive headers/footers unless specifically relevant
            10. Include code snippets, data tables, or references only if they directly contribute to understanding the main content
            
            Use Markdown formatting:
            - Code blocks with language specification (```python)
            - Markdown tables for data
            - Appropriate heading levels and formatting
            
            Remember, this is not simply a summary but a representation of the content that provides a different perspective appropriate to this depth level.
            
            Transition guidance: {transition_context}
            The transition context above provides information about how this section connects to previous or subsequent sections. Use this to ensure your representation maintains narrative flow and properly connects to surrounding content. When transition context is provided, incorporate appropriate connective language or contextual framing.
            
            Output only the final representation text with no explanations or meta-commentary.
        
            
            TEXT:
            {content}
            
            CONTENT:
            """

        try:
            # Set appropriate token limits
            max_tokens = min(self.config.max_tokens, target_word_count * 2)

            # Generate content
            response = await self._call_llm(prompt, max_tokens=max_tokens)
            return response.strip()

        except Exception as e:
            logger.error(
                f"Error generating contextual content: {str(e)}", exc_info=True)
            # Fallback to basic summarization
            return self._fallback_summarize(content, target_word_count)

    async def _call_llm(self, prompt: str, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
        """Call the configured LLM provider to generate text"""
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature

        try:
            if self.config.provider == LLMProvider.OPENAI:
                return await self._call_openai(prompt, max_tokens, temperature)
            elif self.config.provider == LLMProvider.ANTHROPIC:
                return await self._call_anthropic(prompt, max_tokens, temperature)
            elif self.config.provider == LLMProvider.GOOGLE:
                return await self._call_google(prompt, max_tokens, temperature)
            else:
                raise ValueError(
                    f"Unsupported provider: {self.config.provider}")
        except Exception as e:
            logger.error(f"Error calling LLM: {str(e)}", exc_info=True)
            raise

    async def _call_openai(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> str:
        """Call OpenAI API using the official AsyncOpenAI client"""
        try:
            response = await self.config.client.chat.completions.create(
                model=self.config.model.value,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")

    async def _call_anthropic(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> str:
        """Call Anthropic Claude API using the official AsyncAnthropic client"""
        try:
            response = await self.config.client.messages.create(
                model=self.config.model.value,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.content[0].text
        except Exception as e:
            raise Exception(f"Anthropic API error: {str(e)}")

    async def _call_google(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> str:
        """Call Google Gemini API"""
        try:
            response = await self.config.client.aio.models.generate_content(
                model=self.config.model.value, contents=prompt
            )

            return response.text
        except Exception as e:
            raise Exception(f"Google API error: {str(e)}")

    def _generate_document_id(self, title: str, content: str) -> str:
        """Generate a stable document ID based on content hash"""
        # Take first 100 chars and last 100 chars to avoid processing full document
        content_sample = content[:100] + content[-100:]
        hash_input = f"{title}:{content_sample}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]

    # This is not a good fallback, we need to know if it fails in the DB else the app would show something very bad.
    def _fallback_summarize(self, content: str, target_word_count: int) -> str:
        """Fallback summarization method when LLM fails"""
        sentences = re.split(r'(?<=[.!?])\s+', content)

        # If very few sentences, return as is
        if len(sentences) <= 3:
            return content

        # Simple extractive summary - take first sentence and some distributed sentences
        summary = [sentences[0]]  # Always include first sentence

        if len(sentences) > 3:
            # Calculate how many sentences to include based on target word count
            avg_words_per_sentence = len(content.split()) / len(sentences)
            target_sentences = max(
                int(target_word_count / avg_words_per_sentence), 2)

            # Select sentences distributed throughout the text
            if target_sentences < len(sentences):
                indices = np.linspace(
                    1, len(sentences) - 1, target_sentences - 1, dtype=int)
                for idx in indices:
                    summary.append(sentences[idx])
            else:
                summary = sentences

        return ' '.join(summary)

    def switch_provider(
        self,
        provider: LLMProvider,
        model: Optional[LLMModel] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None
    ) -> None:
        """Switch to a different LLM provider"""
        # Update provider
        self.config.provider = provider

        # Update API key if provided, otherwise fetch from environment
        if api_key:
            self.config.api_key = api_key
        else:
            self.config.api_key = self.config._get_api_key(provider)

        # Update API base if provided, otherwise use default
        if api_base:
            self.config.api_base = api_base
        else:
            self.config.api_base = self.config._get_api_base(provider)

        # Set appropriate default model for provider if not specified
        if model:
            self.config.model = model
        else:
            default_models = {
                LLMProvider.OPENAI: LLMModel.GPT_4_TURBO,
                LLMProvider.ANTHROPIC: LLMModel.CLAUDE_3_OPUS,
                LLMProvider.GOOGLE: LLMModel.GEMINI_FLASH,
            }
            self.config.model = default_models.get(provider)
            if not self.config.model:
                raise ValueError(
                    f"No default model available for provider {provider}. Please specify a model.")

        logger.info(
            f"Switched to provider: {provider}, model: {self.config.model}")

    async def determine_optimal_depth_levels(self, document_content: str) -> int:
        """Determine the optimal number of depth levels based on document length and complexity

        Args:
            document_content: The full text content of the document

        Returns:
            int: Recommended number of depth levels
        """
        # Calculate document statistics
        word_count = len(document_content.split())

        # Basic heuristic for determining depth levels based on document size
        if word_count < 10000:  # Very short document
            return 2  # Just summary and full content
        else:
            return 3  # High-level, mid-level, and full content

        # Note: This could be enhanced with more sophisticated analysis in future versions

    async def process_document_with_optimal_depth(
        self,
        documents: List[LangChainDocument],
        title: str,
        author: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        force_depth_levels: Optional[int] = None
    ) -> DepthDocument:
        """Process a document with automatically determined optimal depth levels

        Args:
            documents: List of LangChain Document objects containing content and metadata
            title: Document title
            author: Document author (optional)
            metadata: Additional document metadata (optional)
            force_depth_levels: Force a specific number of depth levels (optional)

        Returns:
            DepthDocument: A document with multiple depth layers
        """
        # Determine optimal depth levels if not forced
        if force_depth_levels:
            self.config.num_depth_levels = force_depth_levels
        else:
            # Calculate total content length for determining optimal depth
            full_content = " ".join([doc.page_content for doc in documents])
            self.config.num_depth_levels = await self.determine_optimal_depth_levels(full_content)

        logger.info(
            f"Processing document with {self.config.num_depth_levels} depth levels")

        # Process document with updated configuration
        return await self.process_document(documents, title, author, metadata)

    def export_to_json(self, depth_doc: DepthDocument, file_path: str) -> None:
        """Export a depth document to JSON file

        Args:
            depth_doc: The document to export
            file_path: Path to save the JSON file
        """
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(depth_doc.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, file_path: str) -> DepthDocument:
        """Load a depth document from JSON file

        Args:
            file_path: Path to the JSON file

        Returns:
            DepthDocument: The loaded document
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return DepthDocument.from_dict(data)
