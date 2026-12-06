TEST - 1: Using IVFFlat
document: Software Engineering
chunks: Chunk size is 5 and usually each chunk contains about 5 sentences
step limit: 9
model: openai/gpt-oss-20b

Student Chatbot evaluation tests: 11/15 passed

1. What is Agile model?
PASS

2. What are four Agile values?
FAIL
Missing: [‘documentation’]
Got: The four Agile values are individuals and interactions over processes and tools, working software, customer collaboration, and responding to change over following a plan.

3. What is the Waterfall model?
PASS

4. What is Software Engineering?
PASS

5. Why is Software Engineering important?
FAIL
Missing: [‘time’]
Got: Software Engineering is important because it imposes discipline on software development, ensures quality software, and helps build complex systems reliably and efficiently.

6. What are the two roles of software?
PASS

7. What are the characteristics of software?
FAIL
Missing: [‘wear and tear’]
Got: Software is intangible, complex, evolves over time, and requires high dependability. It needs continuous updates to remain useful.

8. What is Legacy Software?
PASS

9. What are Software Myths?
PASS

10. What are layers of Software Engineering
PASS

11. What is a Software Process Framework?
FAIL
Missing: [‘umbrella activities’]
Got: A Software Process Framework is an organized approach combining processes, methods, and tools to guide software development. It includes framework activities and task sets.

12. What are the five activities of the Generic Process Model?
PASS

13. What is subnetting?
PASS

14. What is Reactjs?
PASS

15. What is binary search tree?
PASS

Ways to improve:
Increase/experiment with number of chunks
Alternative phrases for keywords in tests
Improve system prompt to be more specific for each question


TEST - 2: Using HNSW

document: Software Engineering
chunks: Chunk size is 5 and usually each chunk contains about 5 sentences
step limit: 9
model: openai/gpt-oss-20b

Student Chatbot evaluation tests: 13/15 passed

PASS  1. What is Agile model?

PASS  2. What are the four Agile values?

PASS  3. What is Waterfall model?

PASS  4. What is Software Engineering?

FAIL  5. Why is Software Engineering important? REAL MISS (Weak answer)
       missing: ['discipline', 'quality', 'complex systems', 'time']
       got:     Software engineering is important because it gives developers a to building reliable, efficient, and maintainable software. - In Unit‑1 Software Engineering.pdf, page 1, the document states that “software engineering provides a structured approach to designing and developing software, which is crucial for creating reliable and efficient applications”【search_documents 0】. - Page 3 of the same file explains how modern systems are increasingly complex and require teams of specialists, highlighting the necessity of engineering principles to manage that complexity【search_documents 1】. - Page 2 discusses how skills in software engineering enable graduate students to develop scalable, secure, and user‑friendly applications such as WhatsApp and Uber, and how this knowledge is broadly applicable across industries【search_documents 2】.

PASS  6. What are the two roles of software?

PASS  7. What are the characteristics of software?

PASS  8. What is Legacy Software?

PASS  9. What are Software Myths?

PASS 10. What are the layers of Software Engineering?

FAIL 11. What is a Software Process Framework? REAL MISS (Incomplete answer, no framework activities or umbrella activities)
       missing: ['framework activities', 'umbrella activities']
       got: A Software Process Framework is an organized, high‑level structure that combines processes, methods, and tools to guide the entire software development lifecycle. It provides the backbone for any software engineering project, ensuring that all necessary activities—such as requirements gathering, communication, risk management, quality assurance, and configuration management—are systematically covered and repeated as needed until the software meets required quality standards【Unit-1 Software Engineering.pdf — page 16】【Unit-1 Software Engineering.pdf — page 17】【Unit-1 Software Engineering.pdf — page 18】.

PASS 12. What are the five activities of the Generic Process Model?

PASS 13. What is subnetting?

PASS 14. What is ReactJS?

PASS 15. What is binary search tree?